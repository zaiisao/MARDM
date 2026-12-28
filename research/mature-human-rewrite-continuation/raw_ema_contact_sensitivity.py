"""Matched raw/EMA denoiser sensitivity to valid-frame contact interventions."""
import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.append('/disk3/anaconda3/envs/yoon_sd/lib/python3.10/site-packages')
sys.path.insert(0, str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from models.foot_contact.geometry import FootState
from utils.datasets import Text2MotionDataset, collate_fn
from utils.motion_process import recover_from_ric
from torch.utils.data import DataLoader

STEPS = (0, 100, 500, 1000, 2000)
TIMES = (2, 25, 47)
VARIANTS = ('posterior', 'shift_plus_one_token', 'left_right_swap',
            'stick_slide_swap', 'states_zero_geometry_kept', 'physical_disabled')


def rms(x):
    return float(x.detach().float().square().mean().sqrt().cpu())


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def intervention_states(states, lengths):
    shifted = states.clone()
    swapped = states.clone()
    for i, length in enumerate(lengths.tolist()):
        n = int(length)
        if n > 4:
            shifted[i, :, 4:n] = states[i, :, :n-4]
            shifted[i, :, :4] = states[i, :, :1]
        else:
            shifted[i, :, :n] = states[i, :, :1]
    lr = states.flip(1)
    for src, dst in ((int(FootState.FLAT_STICKING), int(FootState.FLAT_SLIDING)),
                     (int(FootState.FLAT_SLIDING), int(FootState.FLAT_STICKING)),
                     (int(FootState.FOREFOOT_STICKING), int(FootState.FOREFOOT_SLIDING)),
                     (int(FootState.FOREFOOT_SLIDING), int(FootState.FOREFOOT_STICKING)),
                     (int(FootState.TOE_TIP_STICKING), int(FootState.TOE_TIP_SLIDING)),
                     (int(FootState.TOE_TIP_SLIDING), int(FootState.TOE_TIP_STICKING))):
        swapped[states == src] = dst
    return {'posterior': states, 'shift_plus_one_token': shifted,
            'left_right_swap': lr, 'stick_slide_swap': swapped}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--panel-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--motions', type=int, default=32)
    a = p.parse_args()
    if a.motions != 32:
        raise ValueError('this fixed diagnostic currently defines the first 32 panel motions')
    device = torch.device(a.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Text2MotionDataset resolves the repository's GloVe files relative to cwd.
    os.chdir('/home/sogang/jaehoon/MARDM')
    panel_path = a.panel_dir / 'panel_A2_2000.npz'
    posterior_path = a.panel_dir / 'posterior_plans_2000.npz'
    with np.load(panel_path, allow_pickle=False) as z:
        panel = {k: z[k].copy() for k in z.files}
    with np.load(posterior_path, allow_pickle=False) as z:
        plan_states = torch.as_tensor(z['states'][:a.motions], device=device, dtype=torch.long)
        geometry = torch.as_tensor(z['geometry'][:a.motions], device=device, dtype=torch.float32)

    # Replay the evaluator's first panel batch so the AE latents are the same motions.
    seed = 58021
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    eval_dir = Path('/tmp/physmard-gradient-audit/data/HumanML3D')
    normalizer = Path('/home/sogang/jaehoon/MARDM/datasets/HumanML3D')
    eval_mean = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_mean.npy').astype('float32')
    eval_std = np.load(ROOT / 'utils/eval_mean_std/t2m/eval_std.npy').astype('float32')
    train_mean = np.load(normalizer / 'Mean.npy').astype('float32')
    train_std = np.load(normalizer / 'Std.npy').astype('float32')
    ds = Text2MotionDataset(eval_mean, eval_std, str(eval_dir / 'test.txt'), 't2m',
                            str(eval_dir / 'new_joint_vecs'), str(eval_dir / 'texts'), 4, 196, 20,
                            evaluation=True)
    indices = np.linspace(0, len(ds) - 1, 256, dtype=int).tolist()
    loader = DataLoader(ds, batch_size=32, sampler=indices, num_workers=0,
                        drop_last=True, collate_fn=collate_fn)
    _, _, captions, _, pose, lengths, _ = next(iter(loader))
    captions = np.asarray(captions, dtype='U')
    lengths_np = lengths.detach().cpu().numpy()
    if not np.array_equal(captions, panel['captions'][:a.motions]):
        raise RuntimeError('replayed first-batch captions do not match the saved evaluation panel')
    if not np.array_equal(lengths_np, panel['lengths'][:a.motions]):
        raise RuntimeError('replayed first-batch lengths do not match the saved evaluation panel')
    native = pose.to(device=device, dtype=torch.float32) * torch.as_tensor(eval_std, device=device, dtype=torch.float32) + torch.as_tensor(eval_mean, device=device, dtype=torch.float32)
    replayed_world = recover_from_ric(native.detach().cpu(), 22).numpy()
    world_error = float(np.max(np.abs(replayed_world - panel['gt_world'][:a.motions])))
    if world_error > 1e-6:
        raise RuntimeError(f'replayed validation world motion differs from saved panel by {world_error}')
    ae_input = (native - torch.as_tensor(train_mean, device=device, dtype=torch.float32)) / torch.as_tensor(train_std, device=device, dtype=torch.float32)
    ae = AE_models['AE_Model'](input_width=67)
    ae_ck_path = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
    ae_ck = torch.load(str(ae_ck_path), map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ck['ae'], strict=True)
    ae.to(device).eval()
    with torch.no_grad():
        x0 = ae.encode(ae_input).transpose(1, 2).contiguous()
    b, token_count, latent_dim = x0.shape
    token_lengths = torch.as_tensor(lengths_np // 4, device=device, dtype=torch.long)
    if token_count != 49 or latent_dim != ae.output_emb_width:
        raise RuntimeError(f'unexpected AE latent shape {x0.shape}')
    panel_context = torch.as_tensor(panel['text_features'][:a.motions], device=device, dtype=torch.float32)
    if panel_context.shape != (b, 512):
        raise RuntimeError(f'unexpected saved CLIP context {panel_context.shape}')
    valid = torch.arange(token_count, device=device)[None, :] < token_lengths[:, None]
    partial = valid & ((torch.arange(token_count, device=device)[None, :] + torch.arange(b, device=device)[:, None]) % 2 == 0)
    if not partial.any(1).all():
        raise RuntimeError('partial mask must include at least one valid token per motion')
    masks = {'partial': partial, 'full': valid}
    state_variants = intervention_states(plan_states, torch.as_tensor(lengths_np, device=device))

    # Fixed x0 perturbations are reused across every checkpoint and intervention.
    cpu_gen = torch.Generator(device='cpu').manual_seed(88127)
    noise_by_mask = {}
    for name, mask in masks.items():
        n = int(mask.sum())
        noise_by_mask[name] = torch.randn((n, latent_dim), generator=cpu_gen, dtype=torch.float32).to(device)

    contact_model = ContactModel()
    model = MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width, cond_mode='text',
        temporal_stride=ae.temporal_stride, contact_model=contact_model).to(device).eval()
    rows = []
    ckpt_hashes = {}
    for arm in ('A', 'B'):
        subdir = 'reconstruction' if arm == 'A' else 'physics_c_0.0003890523122530724'
        for step in STEPS:
            checkpoint = a.root / subdir / f'step_{step:04d}.pt'
            ckpt_hashes[f'{arm}:{step}'] = sha256(checkpoint)
            ck = torch.load(str(checkpoint), map_location='cpu', weights_only=False, mmap=True)
            for weights_name, weights_key in (('raw', 'mardm'), ('ema', 'ema_mardm')):
                missing, unexpected = model.load_state_dict(ck[weights_key], strict=False)
                if unexpected or any(not k.startswith('clip_model.') for k in missing):
                    raise RuntimeError(f'checkpoint mismatch: {missing}, {unexpected}')
                model.eval()
                net = model.DiffMLPs.net
                weight = net.physical_embed.weight
                for mask_name, mask in masks.items():
                    latents_in = x0.clone()
                    latents_in[mask] = model.mask_latent.expand(b, token_count, -1)[mask]
                    latents_in[~valid] = 0
                    padding = ~valid
                    with torch.no_grad():
                        context = model.forward(latents_in, panel_context, padding)
                    selected_x0 = x0[mask]
                    selected_context = context[mask]
                    selected_noise = noise_by_mask[mask_name]
                    if selected_noise.shape != selected_x0.shape:
                        raise RuntimeError('fixed noise and selected latent shapes differ')
                    phys_all = {}
                    for plan_name, states in state_variants.items():
                        cond = model.contact_condition(geometry, states, token_count)[mask]
                        phys_all[plan_name] = cond
                    original = phys_all['posterior']
                    zero_state = original.clone(); zero_state[:, :56] = 0
                    phys_all['states_zero_geometry_kept'] = zero_state
                    phys_all['physical_disabled'] = torch.zeros_like(original)
                    proj_state = torch.nn.functional.linear(original[:, :56], weight[:, :56])
                    proj_geometry = torch.nn.functional.linear(original[:, 56:], weight[:, 56:])
                    for timestep in TIMES:
                        t = torch.full((len(selected_x0),), timestep, device=device, dtype=torch.long)
                        xt = model.DiffMLPs.train_diffusion.q_sample(selected_x0, t, noise=selected_noise)
                        mar_proj = net.cond_embed(selected_context)
                        time_proj = net.time_embed(t)
                        # One batched call gives each intervention identical x_t, c, t and noise.
                        x_batch = torch.cat([xt for _ in VARIANTS], dim=0)
                        t_batch = torch.cat([t for _ in VARIANTS], dim=0)
                        c_batch = torch.cat([selected_context for _ in VARIANTS], dim=0)
                        pc_batch = torch.cat([phys_all[name] for name in VARIANTS], dim=0)
                        with torch.no_grad():
                            pred = net(x_batch, t_batch, c_batch, physical_condition=pc_batch)
                        pred = pred.reshape(len(VARIANTS), len(selected_x0), latent_dim)
                        reference = pred[0]
                        zero_state_prediction = pred[4]
                        disabled_prediction = pred[5]
                        for index, variant in enumerate(VARIANTS):
                            diff = pred[index] - reference
                            rows.append({
                                'arm': arm, 'step': step, 'weights': weights_name,
                                'mask': mask_name, 'diffusion_timestep': timestep,
                                'intervention': variant, 'selected_tokens': int(mask.sum()),
                                'projected_contact_state_rms': rms(proj_state),
                                'projected_geometry_rms': rms(proj_geometry),
                                'projected_mar_context_rms': rms(mar_proj),
                                'projected_timestep_rms': rms(time_proj),
                                'contact_to_mar_rms_ratio': rms(proj_state) / rms(mar_proj) if rms(mar_proj) else None,
                                'predicted_x0_rmse_to_target': rms(pred[index] - selected_x0),
                                'predicted_x0_change_rms_vs_posterior': rms(diff),
                                'predicted_x0_change_rms_vs_states_zero_geometry_kept': rms(pred[index] - zero_state_prediction),
                                'predicted_x0_change_rms_vs_physical_disabled': rms(pred[index] - disabled_prediction),
                            })
            del ck
            torch.cuda.empty_cache()

    a.out.parent.mkdir(parents=True, exist_ok=True)
    result = {'weights': 'raw and EMA', 'steps': list(STEPS), 'timesteps': list(TIMES),
        'masks': ['partial 50% valid-token pattern', 'full valid-token mask'], 'variants': list(VARIANTS),
        'motions': a.motions, 'panel_sha256': sha256(panel_path), 'posterior_plan_sha256': sha256(posterior_path),
        'replayed_gt_world_max_abs_error_m': world_error,
        'ae_checkpoint_sha256': sha256(ae_ck_path), 'checkpoint_sha256': ckpt_hashes,
        'state_columns': '0:56 (2 feet x stride 4 x 7 states)', 'geometry_columns': '56:68 (2 x 6)',
        'conditioning_disabled_implementation': 'zero physical-condition tensor; physical_embed has no bias and this equals passing None',
        'configuration': {'panel_seed': seed, 'mar_iterations_context': 'direct existing MAR transformer forward on AE-encoded panel motion with fixed masks',
                          'fixed_x0_noise_seed': 88127, 'timestep_values': list(TIMES), 'geometry': 'saved posterior panel geometry'},
        'rows': rows}
    (a.out / 'raw_ema_contact_sensitivity.json').write_text(json.dumps(result, indent=2) + '\n')
    fields = list(rows[0].keys())
    with (a.out / 'raw_ema_contact_sensitivity.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    zero = [r for r in rows if r['step'] == 0 and r['intervention'] != 'posterior']
    max_zero = max(r['predicted_x0_change_rms_vs_posterior'] for r in zero)
    print(json.dumps({'rows': len(rows), 'motions': b, 'update_zero_max_intervention_delta_rms': max_zero,
                      'out': str(a.out)}, indent=2))


if __name__ == '__main__':
    main()
