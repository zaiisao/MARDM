"""Differentiable MAR sampler feasibility probe on existing trained checkpoints.

Example (from repository root):
  PYTHONPATH=. python research/mar-differentiable-feasibility/mar_probe.py \
    --device cuda:0 --checkpoint /disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt \
    --weights raw --outer 4 --inner 4 --batch 1 --checkpoint-activations

No optimizer steps or checkpoint writes are performed. Only compact CSV/JSON
diagnostics are written under the selected output directory.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from models.AE import AE_models
from models.MARDM import MARDM_models, cosine_schedule
from models.foot_contact import ContactModel
from models.foot_contact.geometry import (
    FootState, SLIDE, STICK, classify_contact_transitions,
    foot_measurements, support_indices,
)
from models.physical_likelihood import physical_nll
from diffusions.diffusion import create_diffusion
from utils.motion_process import recover_from_ric


ROOT = Path(__file__).resolve().parents[2]
PANEL = Path('/disk2/janine/mardm_mature_human_rewrite_20261225_recovery_from_2000/contact_panels/panel_A2_2000.npz')
AE_CKPT = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
POST_CKPT = Path('/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt')
PRIOR_CKPT = Path('/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt')
NORM = Path('/home/sogang/jaehoon/MARDM/datasets/HumanML3D')


def load_models(checkpoint_path, weight_kind, device, load_clip=False):
    # The saved panel already contains the real CLIP features, so do not load CLIP.
    from models.MARDM import MARDM
    if not load_clip:
        MARDM.load_and_freeze_clip = lambda *args: None
    contact = ContactModel()
    model = MARDM_models['MARDM-DDPM-XL'](
        ae_dim=512, cond_mode='text', temporal_stride=4, contact_model=contact
    )
    ck = torch.load(str(checkpoint_path), map_location='cpu', weights_only=False, mmap=True)
    key = 'mardm' if weight_kind == 'raw' else 'ema_mardm'
    missing, unexpected = model.load_state_dict(ck[key], strict=False)
    if unexpected or any(not k.startswith('clip_model.') for k in missing):
        raise RuntimeError(f'checkpoint mismatch missing={missing}, unexpected={unexpected}')
    del ck
    model.to(device).eval()

    ae = AE_models['AE_Model'](input_width=67)
    ae_ck = torch.load(AE_CKPT, map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ck['ae'], strict=True)
    del ae_ck
    ae.to(device).eval().requires_grad_(False)

    posterior = ContactModel()
    post_ck = torch.load(POST_CKPT, map_location='cpu', weights_only=True)
    posterior.load_state_dict(post_ck['state_dict'], strict=True)
    posterior.to(device).eval().requires_grad_(False)
    prior = ContactModel()
    prior_ck = torch.load(PRIOR_CKPT, map_location='cpu', weights_only=True)
    prior.load_state_dict(prior_ck['state_dict'], strict=True)
    prior.to(device).eval().requires_grad_(False)
    return model, ae, posterior, prior


def training_baseline(args, device):
    """Measure the existing training objective with no optimizer/EMA update."""
    if device.type != 'cuda':
        raise RuntimeError('the training baseline is specified for an A6000 CUDA device')
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    import copy
    import importlib.util
    runner_path = ROOT / 'research/human-rewrite-gradient-conflict/run.py'
    spec = importlib.util.spec_from_file_location('physmard_existing_runner', runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    mean_np = np.load(NORM / 'Mean.npy').astype('float32')
    std_np = np.load(NORM / 'Std.npy').astype('float32')
    mean = torch.as_tensor(mean_np, device=device)
    std = torch.as_tensor(std_np, device=device)
    train = runner.dataset('train', mean_np, std_np)
    model, ae, posterior, _prior = load_models(args.checkpoint, args.weights, device, load_clip=True)
    model.train(); model.clip_model.eval()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ck = torch.load(str(args.checkpoint), map_location='cpu', weights_only=False, mmap=True)
    ema.load_state_dict(ck['ema_mardm'], strict=False)
    del ck
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=2e-5, betas=(.9, .99), weight_decay=0.)
    trainable = [p for p in model.parameters() if p.requires_grad]
    # Materialize Adam's post-first-update buffers without calling optimizer.step().
    for parameter in trainable:
        optimizer.state[parameter] = {
            'step': torch.zeros((), device=device),
            'exp_avg': torch.zeros_like(parameter),
            'exp_avg_sq': torch.zeros_like(parameter),
        }
    if device.type == 'cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
    batch = runner.batch_at(train, np.arange(args.batch), args.seed, device)
    start = time.perf_counter()
    recon, terms, times = runner.objective(model, ae, posterior, batch, mean, std,
                                           args.c_pidm, args.seed + 1)
    physics = sum(terms.values())
    (recon + physics).backward()
    if device.type == 'cuda': torch.cuda.synchronize()
    end = time.perf_counter()
    combined_peak_allocated = torch.cuda.max_memory_allocated(device)/2**20
    combined_peak_reserved = torch.cuda.max_memory_reserved(device)/2**20
    combined_recon_value = float(recon.detach())
    combined_physics_value = float(physics.detach())
    combined_components = {k:float(v.detach()) for k, v in terms.items()}
    times_used = times.detach().cpu().tolist()
    gradient_finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in trainable)
    compare_names = ['DiffMLPs.net.physical_embed.weight', 'input_process.poseEmbedding.weight',
                     'MARTransformer.0.adaLN_modulation.1.weight']
    named = dict(model.named_parameters())
    combined_grads = {name: named[name].grad.detach().clone() for name in compare_names
                      if named[name].grad is not None}
    del recon, terms, physics, times
    optimizer.zero_grad(set_to_none=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
    split_start = time.perf_counter()
    rec_only, unused_terms, _ = runner.objective(model, ae, posterior, batch, mean, std,
                                                  args.c_pidm, args.seed + 1)
    rec_only.backward()
    del rec_only, unused_terms
    physics_recon, physics_terms, _ = runner.objective(model, ae, posterior, batch, mean, std,
                                                        args.c_pidm, args.seed + 1)
    split_reconstruction_value = float(physics_recon.detach())
    del physics_recon
    physics_only = sum(physics_terms.values())
    physics_only.backward()
    if device.type == 'cuda': torch.cuda.synchronize()
    split_end = time.perf_counter()
    split_finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in trainable)
    split_error = {}
    for name, base_grad in combined_grads.items():
        split_grad = named[name].grad
        if split_grad is not None:
            split_error[name] = float((split_grad - base_grad).norm() / base_grad.norm().clamp_min(1e-12))
    row = dict(run_id=str(time.time_ns()), phase=args.phase, kind='existing_runner_objective_no_optimizer_step', checkpoint=str(args.checkpoint),
               weights=args.weights, device=str(device), gpu=torch.cuda.get_device_name(device),
               batch_size=args.batch, data_indices=list(range(args.batch)), seed=args.seed,
               c_pidm=args.c_pidm, reconstruction=combined_recon_value,
               physical=combined_physics_value, components=combined_components,
               forward_backward_seconds=end-start, motions_per_second=args.batch/(end-start),
               diffusion_timesteps=times_used, gradients_finite=gradient_finite,
               peak_allocated_mib=combined_peak_allocated,
               peak_reserved_mib=combined_peak_reserved,
               optimizer_state_materialized=True,
               ema_model_resident=True,
               trainable_parameter_count=sum(p.numel() for p in trainable),
               split_backward_seconds=split_end-split_start,
               split_backward_motions_per_second=args.batch/(split_end-split_start),
               split_backward_gradients_finite=split_finite,
               split_peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
               split_peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20,
               split_vs_combined_relative_gradient_error=split_error,
               split_reconstruction=split_reconstruction_value,
               split_physical=float(physics_only.detach()),
               frozen_ae_and_contact=True, optimizer_step_called=False, ema_update_called=False)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'training_baseline.json').write_text(json.dumps(row, indent=2) + '\n')
    append_runtime_csv(args.output / 'runtime_memory.csv', row, 'training_baseline')
    print(json.dumps(row, indent=2), flush=True)


def load_panel(indices, device):
    with np.load(PANEL, allow_pickle=False) as f:
        lengths = torch.as_tensor(f['lengths'][indices], device=device, dtype=torch.long)
        text = torch.as_tensor(f['text_features'][indices], device=device, dtype=torch.float32)
        geometry = torch.as_tensor(f['geometry'][indices], device=device, dtype=torch.float32)
        states = torch.as_tensor(f['states'][indices], device=device, dtype=torch.long)
        captions = f['captions'][indices].tolist()
        gt_world = torch.as_tensor(f['gt_world'][indices], device=device, dtype=torch.float32)
    return text, lengths, geometry, states, captions, gt_world


def contact_condition(source, posterior, prior, text, lengths, geometry, states, gt_world):
    if source == 'saved':
        return geometry, states
    if source == 'prior':
        geom, st = prior.sample_prior(text, lengths, states.shape[-1])
        return geom, st
    b, frames = gt_world.shape[:2]
    ankle = gt_world[:, :, [7, 8]].transpose(1, 2).reshape(2 * b, frames, 3)
    toe = gt_world[:, :, [10, 11]].transpose(1, 2).reshape(2 * b, frames, 3)
    sides = torch.arange(2, device=text.device).repeat(b)
    geom, st = posterior.sample_posterior(
        ankle, toe, lengths.repeat_interleave(2), sides, text.repeat_interleave(2, 0)
    )
    return geom.reshape(b, 12), st.reshape(b, 2, frames)


def physical_residuals(decoded, lengths, mean, std, geometry, states, include_per_source=True):
    """Unweighted physical measurements; bins use the prescribed contact plan."""
    b, frames, _ = decoded.shape
    world = recover_from_ric(decoded.float() * std + mean, 22)
    feet = world[:, :, [7, 8, 10, 11]].reshape(b, frames, 2, 2, 3).permute(0, 2, 3, 1, 4)
    ankle, toe = feet[:, :, 0], feet[:, :, 1]
    points, pitch, flat_pitch = foot_measurements(
        ankle.reshape(2 * b, frames, 3), toe.reshape(2 * b, frames, 3),
        geometry.reshape(2 * b, 6),
    )
    points = points.reshape(b, 2, frames, 3, 3)
    support_id = support_indices(states)
    support = points.gather(3, support_id[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
    edge_cls = classify_contact_transitions(states[:, :, :-1], states[:, :, 1:])
    valid = torch.arange(frames, device=decoded.device)[None, None, :-1] < (lengths[:, None, None] - 1)
    velocity = torch.diff(support, dim=2) * 20
    root = world[:, :, 0]
    root_v3 = torch.diff(root, dim=1) * 20
    root_v = root_v3[..., [0, 2]]
    root_h_speed = root_v.norm(dim=-1)
    root_valid = torch.arange(frames - 1, device=decoded.device)[None] < (lengths[:, None] - 1)
    root_travel = (root_h_speed * root_valid).sum(1) / 20
    terminal = root[torch.arange(b, device=decoded.device), (lengths - 1).clamp_min(0)]
    frame_valid = torch.arange(frames, device=decoded.device)[None] < lengths[:, None]
    penetration = (-points[..., 1]).amin(dim=-1).relu()
    penetration = penetration * frame_valid[:, None]
    rel = world - root[:, :, None, :]
    joint_velocity = torch.diff(world, dim=1) * 20
    relative_velocity = torch.diff(rel, dim=1) * 20
    relative_speed_values = relative_velocity[..., 1:, :].norm(dim=-1)
    edge_joint_valid = root_valid[:, :, None].expand(-1, -1, 21)
    relative_speed = relative_speed_values[edge_joint_valid].mean()
    joint_speed = joint_velocity.norm(dim=-1)[root_valid[:, :, None].expand(-1, -1, 22)].mean()
    rom = []
    for bi, n in enumerate(lengths.tolist()):
        q05 = torch.quantile(rel[bi, :n, 1:], .05, dim=0)
        q95 = torch.quantile(rel[bi, :n, 1:], .95, dim=0)
        rom.append((q95 - q05).norm(dim=-1).mean())
    root_smooth = torch.nn.functional.avg_pool1d(root_v.transpose(1, 2), 5, 1, 2, count_include_pad=False).transpose(1, 2)
    root_hf = root_v - root_smooth
    ground_frame = (states != FootState.AIRBORNE) & frame_valid[:, None]
    air_frame = (states == FootState.AIRBORNE) & frame_valid[:, None]
    result = {
        'root_horizontal_speed_m_s': float(root_h_speed[root_valid].mean()),
        'root_horizontal_travel_m_mean': float(root_travel.mean()),
        'root_horizontal_displacement_m_mean': float((terminal[:, [0, 2]] - root[:, 0, [0, 2]]).norm(dim=-1).mean()),
        'root_3d_speed_m_s': float(root_v3.norm(dim=-1)[root_valid].mean()),
        'root_high_frequency_velocity_rms_m_s': float(root_hf.square().sum(-1)[root_valid].mean().sqrt()),
        'whole_body_joint_speed_m_s': float(joint_speed),
        'root_relative_joint_speed_m_s': float(relative_speed),
        'root_relative_joint_rom_m_mean': float(torch.stack(rom).mean()),
        'max_ground_penetration_m': float(penetration.amax()),
        'mean_ground_penetration_m': float(penetration.sum() / (frame_valid.sum() * 2)),
        'support_height_ground_mean_m': float(support[..., 1][ground_frame].mean()) if ground_frame.any() else None,
        'airborne_support_height_mean_m': float(support[..., 1][air_frame].mean()) if air_frame.any() else None,
    }
    masks = {'stick': edge_cls == STICK, 'slide': edge_cls == SLIDE,
             'air': (states[:, :, :-1] == FootState.AIRBORNE) & (states[:, :, 1:] == FootState.AIRBORNE)}
    for name, mask in masks.items():
        mask = mask & valid
        if name in ('stick', 'slide') and mask.any():
            hv = velocity[..., [0, 2]].norm(dim=-1)[mask]
            result[f'{name}_support_horizontal_speed_m_s'] = float(hv.mean())
            result[f'{name}_support_horizontal_speed_edges'] = int(mask.sum())
        elif name == 'air' and mask.any():
            av = torch.diff(feet, dim=3) * 20
            av_speed = av.norm(dim=-1)
            result['air_ankle_toe_speed_m_s'] = float(av_speed[mask[:, :, None, :].expand(-1, -1, 2, -1)].mean())
            result['airborne_edges'] = int(mask.sum())
    if include_per_source and b > 1:
        result['per_source'] = [
            physical_residuals(decoded[i:i+1], lengths[i:i+1], mean, std,
                               geometry[i:i+1], states[i:i+1], include_per_source=False)
            for i in range(b)
        ]
    return result


def ranked_masks(lengths, max_len, outer, device, seed):
    b = len(lengths)
    torch.manual_seed(seed)
    pad = torch.arange(max_len, device=device)[None] >= lengths[:, None]
    priority = torch.rand(b, max_len, device=device).masked_fill(pad, 1e5)
    ranks = priority.argsort(1).argsort(1)
    t = torch.linspace(0, 1, outer, device=device)
    counts = (cosine_schedule(t)[:, None] * lengths[None]).round().long().clamp_min(1)
    masks = ranks[None] < counts[..., None]
    return pad, masks


def append_runtime_csv(path, row, kind):
    fields = ['run_id', 'phase', 'kind', 'checkpoint', 'weights', 'device', 'gpu', 'batch', 'frames',
              'outer', 'inner', 'method', 'contact_source', 'trim', 'activation_checkpoint',
              'forward_seconds', 'backward_seconds', 'total_seconds', 'motions_per_second',
              'peak_allocated_mib', 'peak_reserved_mib', 'token_predictions',
              'diffusion_network_calls', 'gradients_finite', 'split_backward_seconds',
              'split_peak_allocated_mib', 'split_peak_reserved_mib',
              'split_gradient_error_json', 'native_reference_seconds', 'loss_components_json']
    values = dict(run_id=row.get('run_id'), phase=row.get('phase'), kind=kind, checkpoint=row.get('checkpoint'), weights=row.get('weights'),
                  device=row.get('device'), gpu=row.get('gpu'), batch=row.get('batch_size', row.get('batch')),
                  frames=row.get('frames'), outer=row.get('outer'), inner=row.get('inner'),
                  method=row.get('method'), contact_source=row.get('contact_source'), trim=row.get('trim'),
                  activation_checkpoint=row.get('activation_checkpoint'),
                  forward_seconds=row.get('forward_seconds'), backward_seconds=row.get('backward_seconds'),
                  total_seconds=row.get('total_seconds'), motions_per_second=row.get('motions_per_second'),
                  peak_allocated_mib=row.get('peak_allocated_mib'), peak_reserved_mib=row.get('peak_reserved_mib'),
                  token_predictions=row.get('token_predictions'), diffusion_network_calls=row.get('diffusion_network_calls'),
                  gradients_finite=row.get('all_grads_finite', row.get('gradients_finite')),
                  split_backward_seconds=row.get('split_backward_seconds'),
                  split_peak_allocated_mib=row.get('split_peak_allocated_mib'),
                  split_peak_reserved_mib=row.get('split_peak_reserved_mib'),
                  split_gradient_error_json=json.dumps(row.get('split_vs_combined_relative_gradient_error', {}), sort_keys=True),
                  native_reference_seconds=row.get('native_reference_seconds'),
                  loss_components_json=json.dumps(row.get('components', {}), sort_keys=True))
    existing_rows = []
    if path.exists():
        with path.open(newline='') as f:
            reader = csv.DictReader(f)
            old_fields = reader.fieldnames or []
            existing_rows = list(reader)
        if old_fields != fields:
            temporary = path.with_suffix('.csv.tmp')
            with temporary.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
                writer.writeheader(); writer.writerows(existing_rows)
            temporary.replace(path)
    exists = path.exists()
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        if not exists:
            writer.writeheader()
        writer.writerow(values)


def differentiable_rollout(model, text, lengths, geometry, states, masks, diff,
                           trim, use_checkpoint, method, seed=2901):
    b, l = masks.shape[1:]
    dev = text.device
    z = model.mask_latent.expand(b, l, -1).clone()
    z = z.masked_fill((torch.arange(l, device=dev)[None] >= lengths[:, None])[..., None], 0.)
    plans = model.contact_condition(geometry, states, l)
    transitions = torch.cat((masks, torch.zeros_like(masks[:1])), dim=0)
    outputs, token_predictions, network_calls = [], 0, 0
    for i in range(masks.shape[0]):
        active = masks[i]
        keep = active & ~transitions[i + 1] if trim else active
        n = int(keep.sum())
        if n == 0:
            continue
        token_predictions += n
        z = torch.where(active[..., None], model.mask_latent, z)
        c = model.forward(z, text, torch.arange(l, device=dev)[None] >= lengths[:, None])[keep]
        cond = plans[keep]
        noise_shape = (int(active.sum()), model.ae_dim)
        select = keep[active]
        # Dedicated generator makes common random numbers independent of token trimming.
        def chain(cond_c, cond_p, round_index=i, full_noise_shape=noise_shape, row_select=select):
            gen = torch.Generator(device=dev).manual_seed(seed + round_index * 1009)
            x = torch.randn(full_noise_shape, device=dev, generator=gen)[row_select]
            kwargs = dict(c=cond_c, physical_condition=cond_p)
            for j in reversed(range(diff.num_timesteps)):
                t = torch.full((len(x),), j, device=dev, dtype=torch.long)
                if method == 'ddim':
                    # eta=0; the initial x noise is the only stochastic input.
                    x = diff.ddim_sample(model.DiffMLPs.net, x, t, clip_denoised=False,
                                         model_kwargs=kwargs, eta=0.)['sample']
                else:
                    out = diff.p_mean_variance(model.DiffMLPs.net, x, t,
                                               clip_denoised=False, model_kwargs=kwargs)
                    eps = torch.randn(full_noise_shape, device=dev, generator=gen)[row_select]
                    x = out['mean'] + (t != 0).float()[:, None] * torch.exp(.5 * out['log_variance']) * eps
            return x

        y = checkpoint(chain, c, cond, use_reentrant=False) if use_checkpoint else chain(c, cond)
        outputs.append(y)
        network_calls += n * diff.num_timesteps
        z = z.clone()
        z[keep] = y
    return z, outputs, token_predictions, network_calls


@torch.no_grad()
def native_generate_with_replayed_noise(model, text, lengths, geometry, states,
                                        outer, diff, method, seed=192):
    """Use the production MAR outer loop with common per-round inner noise."""
    original_sample, original_encode = model.DiffMLPs.sample, model.encode_text
    calls = [0]

    def sample(z, temperature=1., cfg=1., physical_condition=None):
        i = calls[0]; calls[0] += 1
        dev = z.device
        gen = torch.Generator(device=dev).manual_seed(2901 + i * 1009)
        noise_shape = (z.shape[0], model.ae_dim)
        x = torch.randn(noise_shape, device=dev, generator=gen)
        kwargs = dict(c=z, physical_condition=physical_condition)
        for j in reversed(range(diff.num_timesteps)):
            t = torch.full((len(x),), j, device=dev, dtype=torch.long)
            if method == 'ddim':
                x = diff.ddim_sample(model.DiffMLPs.net, x, t, clip_denoised=False,
                                     model_kwargs=kwargs, eta=0.)['sample']
            else:
                out = diff.p_mean_variance(model.DiffMLPs.net, x, t,
                                           clip_denoised=False, model_kwargs=kwargs)
                eps = torch.randn(noise_shape, device=dev, generator=gen)
                x = out['mean'] + (t != 0).float()[:, None] * torch.exp(.5 * out['log_variance']) * eps
        return x

    model.DiffMLPs.sample = sample
    model.encode_text = lambda _unused: text
    try:
        torch.manual_seed(seed)
        return model.generate(None, lengths, outer, 1., geometry, states).transpose(1, 2)
    finally:
        model.DiffMLPs.sample = original_sample
        model.encode_text = original_encode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--weights', choices=('raw', 'ema'), default='raw')
    p.add_argument('--outer', type=int, default=4)
    p.add_argument('--inner', type=int, default=4)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--method', choices=('ddim', 'ddpm'), default='ddim')
    p.add_argument('--checkpoint-activations', action='store_true')
    p.add_argument('--trim', action='store_true')
    p.add_argument('--native-parity', action='store_true',
                   help='compare against production MARDM.generate with replayed common noise')
    p.add_argument('--trim-parity', action='store_true',
                   help='compare trimmed outputs and full-generator gradients against an untrimmed reference')
    p.add_argument('--gradient-reference-method', choices=('ddim', 'ddpm'),
                   help='compare generator gradients against an 18×50 full-sampler reference')
    p.add_argument('--training-baseline', action='store_true',
                   help='measure the existing batch objective with no optimizer step')
    p.add_argument('--c-pidm', type=float, default=0.0003890523122530724)
    p.add_argument('--seed', type=int, default=3407)
    p.add_argument('--phase', choices=('warmup', 'measured'), default='measured')
    p.add_argument('--save-generated', action='store_true',
                   help='save compact world-coordinate panel arrays on the server (ignored by Git)')
    p.add_argument('--indices', type=int, nargs='*')
    p.add_argument('--contact-source', choices=('saved', 'posterior', 'prior'), default='posterior')
    p.add_argument('--output', type=Path, default=ROOT / 'research/mar-differentiable-feasibility/results')
    a = p.parse_args()
    if not (2 <= a.outer <= 18 and 2 <= a.inner <= 50 and 1 <= a.batch <= 256):
        p.error('outer 2..18, inner 2..50, batch 1..256 required')
    if not torch.cuda.is_available() and torch.device(a.device).type == 'cuda':
        raise RuntimeError('CUDA requested but unavailable in the project environment')
    dev = torch.device(a.device)
    if dev.type == 'cuda':
        torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    np.random.seed(a.seed)
    if dev.type == 'cuda':
        torch.cuda.set_device(dev)
    torch.set_num_threads(2)
    if a.training_baseline:
        training_baseline(a, dev)
        return
    ids = a.indices if a.indices is not None else list(range(a.batch))
    if len(ids) != a.batch:
        p.error('--indices count must equal --batch')
    text, lengths, geometry, states, captions, gt_world = load_panel(ids, dev)
    model, ae, posterior, prior = load_models(a.checkpoint, a.weights, dev)
    a.output.mkdir(parents=True, exist_ok=True)
    plan_key = hashlib.sha1(','.join(map(str, ids)).encode()).hexdigest()[:12]
    plan_path = a.output / f'contact_plan_{a.contact_source}_seed{a.seed}_{plan_key}.npz'
    if plan_path.exists():
        with np.load(plan_path, allow_pickle=False) as plan:
            if not np.array_equal(plan['ids'], np.asarray(ids)) or not np.array_equal(plan['lengths'], lengths.cpu().numpy()):
                raise ValueError(f'cached contact plan does not match requested panel rows: {plan_path}')
            geometry = torch.as_tensor(plan['geometry'], device=dev, dtype=torch.float32)
            states = torch.as_tensor(plan['states'], device=dev, dtype=torch.long)
    else:
        geometry, states = contact_condition(a.contact_source, posterior, prior,
                                             text, lengths, geometry, states, gt_world)
        np.savez_compressed(plan_path, ids=np.asarray(ids), lengths=lengths.cpu().numpy(),
                            geometry=geometry.cpu().numpy(), states=states.cpu().numpy())
    max_frames = int(lengths.max())
    if max_frames % 4:
        max_frames = min(196, ((max_frames + 3) // 4) * 4)
    token_len = max_frames // 4
    lengths_tok = ((lengths + 3) // 4).clamp_max(token_len)
    states = states[:, :, :max_frames]
    model.diffmlps_batch_mul = 1
    diff = create_diffusion(timestep_respacing=str(a.inner), noise_schedule='cosine',
                            predict_xstart=True, learn_sigma=False)
    pad, masks = ranked_masks(lengths_tok, token_len, a.outer, dev, seed=192)
    mean = torch.as_tensor(np.load(NORM / 'Mean.npy'), device=dev, dtype=torch.float32)
    std = torch.as_tensor(np.load(NORM / 'Std.npy'), device=dev, dtype=torch.float32)
    model.zero_grad(set_to_none=True)
    full_reference = None
    full_reference_components = None
    full_reference_seconds = None
    reference_kind = None
    if a.trim_parity or a.gradient_reference_method:
        if not a.trim:
            p.error('gradient reference comparisons require --trim')
        if a.trim_parity and (a.outer > 8 or a.inner > 16 or a.batch > 2):
            p.error('use the smaller reference config for --trim-parity: outer<=8, inner<=16, batch<=2')
        if a.gradient_reference_method and (a.outer != 18 or a.batch > 4):
            p.error('18×50 gradient reference comparisons require outer=18 and batch<=4')
        if a.gradient_reference_method and a.trim_parity:
            p.error('choose one reference mode per run')
        reference_inner = 50 if a.gradient_reference_method else a.inner
        reference_method = a.gradient_reference_method or a.method
        reference_trim = False if a.trim_parity else True
        reference_checkpoint = False if a.trim_parity else a.checkpoint_activations
        reference_kind = dict(outer=a.outer, inner=reference_inner, method=reference_method,
                              trim=reference_trim, checkpoint=reference_checkpoint)
        reference_diff = create_diffusion(timestep_respacing=str(reference_inner), noise_schedule='cosine',
                                          predict_xstart=True, learn_sigma=False)
        if dev.type == 'cuda': torch.cuda.synchronize()
        ref_start = time.perf_counter()
        ref_z, _, _, _ = differentiable_rollout(
            model, text, lengths_tok, geometry, states, masks, reference_diff,
            reference_trim, reference_checkpoint, reference_method)
        ref_decoded = ae.decode(ref_z.transpose(1, 2))
        ref_terms = physical_nll(ref_decoded, lengths, mean, std, geometry, states,
                                 posterior.observation_likelihood,
                                 torch.ones(len(lengths), device=dev), 1.0)
        sum(ref_terms.values()).backward()
        full_reference = {name: (param.grad.detach().cpu().clone() if param.grad is not None else None)
                          for name, param in model.named_parameters() if param.requires_grad}
        full_reference_components = {k:float(v.detach()) for k, v in ref_terms.items()}
        full_reference_z = ref_z.detach().cpu()
        model.zero_grad(set_to_none=True)
        del ref_z, ref_decoded, ref_terms
        if dev.type == 'cuda': torch.cuda.synchronize()
        full_reference_seconds = time.perf_counter() - ref_start
    native_z = None
    native_seconds = None
    if a.native_parity:
        if dev.type == 'cuda': torch.cuda.synchronize()
        native_start = time.perf_counter()
        native_z = native_generate_with_replayed_noise(
            model, text, lengths_tok, geometry, states, a.outer, diff, a.method)
        if dev.type == 'cuda': torch.cuda.synchronize()
        native_seconds = time.perf_counter() - native_start
    if dev.type == 'cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(dev)
    start = time.perf_counter()
    z, rounds, token_predictions, network_calls = differentiable_rollout(
        model, text, lengths_tok, geometry, states, masks, diff, a.trim,
        a.checkpoint_activations, a.method)
    native_delta = None
    native_decoded_delta = None
    native_component_delta = None
    if a.native_parity:
        native_delta = float((z.detach() - native_z).abs().max())
    cross_round_grad = None
    if len(rounds) > 1:
        cross = torch.autograd.grad(rounds[-1].square().mean(), rounds[0], retain_graph=True,
                                    allow_unused=True)[0]
        cross_round_grad = float(cross.norm()) if cross is not None else 0.0
    decoded = ae.decode(z.transpose(1, 2))
    # Fixed common scale 1.0: posterior_variance == c_pidm. Residual terms are
    # reported individually; no timestep-dependent variance is selected.
    terms = physical_nll(decoded, lengths, mean, std, geometry, states,
                         posterior.observation_likelihood, torch.ones(len(lengths), device=dev), 1.0)
    loss = sum(terms.values())
    if a.native_parity:
        with torch.no_grad():
            native_decoded = ae.decode(native_z.transpose(1, 2))
            native_terms = physical_nll(
                native_decoded, lengths, mean, std, geometry, states,
                posterior.observation_likelihood, torch.ones(len(lengths), device=dev), 1.0)
            native_decoded_delta = float((decoded.detach() - native_decoded).abs().max())
            native_component_delta = {k: abs(float(terms[k].detach()) - float(native_terms[k])) for k in terms}
    residuals = physical_residuals(decoded, lengths, mean, std, geometry, states)
    if dev.type == 'cuda': torch.cuda.synchronize()
    forward_end = time.perf_counter()
    for y in rounds:
        y.retain_grad()
    z.retain_grad()
    loss.backward()
    if dev.type == 'cuda': torch.cuda.synchronize()
    end = time.perf_counter()
    named = dict(model.named_parameters())
    grad_names = ['DiffMLPs.net.physical_embed.weight', 'input_process.poseEmbedding.weight',
                  'MARTransformer.0.adaLN_modulation.1.weight']
    grads = {n: float(named[n].grad.norm()) if named[n].grad is not None else None for n in grad_names}
    trim_gradient_comparison = None
    trim_component_comparison = None
    trim_latent_error = None
    gradient_reference_comparison = None
    if a.trim_parity or a.gradient_reference_method:
        groups = {'generator': [0., 0., 0., 0.], 'diffusion_mlp': [0., 0., 0., 0.],
                  'physical_embed': [0., 0., 0., 0.], 'mar_transformer': [0., 0., 0., 0.]}
        for name, parameter in named.items():
            if not parameter.requires_grad:
                continue
            g0, g1 = full_reference.get(name), parameter.grad
            if g0 is None and g1 is None:
                continue
            a0 = torch.zeros_like(g1, device='cpu') if g0 is None else g0
            a1 = torch.zeros_like(a0) if g1 is None else g1.detach().cpu()
            vals = (float((a0 * a0).sum()), float((a1 * a1).sum()),
                    float((a0 * a1).sum()), float(((a1 - a0) ** 2).sum()))
            for group in groups:
                if group == 'generator' or (group == 'diffusion_mlp' and name.startswith('DiffMLPs.')) or \
                   (group == 'physical_embed' and name == 'DiffMLPs.net.physical_embed.weight') or \
                   (group == 'mar_transformer' and name.startswith('MARTransformer.')):
                    accum = groups[group]
                    for j, value in enumerate(vals):
                        accum[j] += value
        trim_gradient_comparison = {}
        for group, (n0, n1, dot, err) in groups.items():
            trim_gradient_comparison[group] = dict(
                relative_error=(err ** .5) / max(n0 ** .5, 1e-20),
                cosine=dot / max((n0 * n1) ** .5, 1e-20),
                full_norm=n0 ** .5, trimmed_norm=n1 ** .5)
        trim_component_comparison = {k:abs(terms[k].item() - full_reference_components[k]) for k in terms}
        trim_latent_error = float((z.detach().cpu() - full_reference_z).abs().max())
    run_id = str(time.time_ns())
    generated_path = None
    if a.save_generated:
        generated_path = a.output / f'generated_{run_id}.npz'
        world = recover_from_ric(decoded.detach().float() * std + mean, 22)
        np.savez_compressed(generated_path, world=world.cpu().numpy(),
                            states=states.cpu().numpy(), geometry=geometry.cpu().numpy(),
                            lengths=lengths.cpu().numpy(), panel_ids=np.asarray(ids))
    row = dict(run_id=run_id, phase=a.phase, checkpoint=str(a.checkpoint), weights=a.weights, panel_ids=ids, captions=captions,
               device=str(dev), gpu=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu',
               batch=a.batch, frames=max_frames, outer=a.outer, inner=a.inner, method=a.method,
               contact_source=a.contact_source,
               generated_array_path=str(generated_path) if generated_path else None,
               trim=a.trim, activation_checkpoint=a.checkpoint_activations,
               token_predictions=token_predictions, diffusion_network_calls=network_calls,
               forward_seconds=forward_end-start, backward_seconds=end-forward_end,
               total_seconds=end-start, motions_per_second=a.batch/(end-start),
               peak_allocated_mib=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type == 'cuda' else None,
               peak_reserved_mib=torch.cuda.max_memory_reserved(dev)/2**20 if dev.type == 'cuda' else None,
               loss=float(loss.detach()), components={k:float(v.detach()) for k,v in terms.items()},
               unweighted_residuals=residuals,
               native_latent_max_abs_error=native_delta,
               native_decoded_max_abs_error=native_decoded_delta,
               native_physical_component_abs_error=native_component_delta,
               native_reference_seconds=native_seconds,
               reference_configuration=reference_kind,
               reference_seconds=full_reference_seconds,
               reference_latent_max_abs_error=trim_latent_error,
               reference_physical_component_abs_error=trim_component_comparison,
               reference_gradient_comparison=trim_gradient_comparison,
               trim_full_reference_seconds=full_reference_seconds if a.trim_parity else None,
               trim_full_latent_max_abs_error=trim_latent_error if a.trim_parity else None,
               trim_full_physical_component_abs_error=trim_component_comparison if a.trim_parity else None,
               trim_full_gradient_comparison=trim_gradient_comparison if a.trim_parity else None,
               gradient_reference_comparison=trim_gradient_comparison if a.gradient_reference_method else None,
               generated_latent_grad_norm=float(z.grad.norm()) if z.grad is not None else None,
               final_round_to_first_round_grad_norm=cross_round_grad,
               frozen_ae_and_contact_gradients_absent=all(p.grad is None for p in list(ae.parameters()) + list(posterior.parameters()) + list(prior.parameters())),
               round_output_grad_norms=[float(y.grad.norm()) if y.grad is not None else None for y in rounds],
               parameter_grad_norms=grads, all_grads_finite=all(v is not None and np.isfinite(v) for v in grads.values()))
    name = f"panel{plan_key}_{a.weights}_{a.method}_o{a.outer}_i{a.inner}_b{a.batch}_{'trim' if a.trim else 'full'}_{'ckpt' if a.checkpoint_activations else 'plain'}_{run_id}.json"
    (a.output / name).write_text(json.dumps(row, indent=2) + '\n')
    append_runtime_csv(a.output / 'runtime_memory.csv', row, 'differentiable_generation')
    print(json.dumps(row, indent=2), flush=True)


if __name__ == '__main__':
    main()
