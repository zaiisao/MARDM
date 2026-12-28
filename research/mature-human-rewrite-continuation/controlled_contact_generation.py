"""Matched generated-motion contact-plan interventions on a historical 32-motion panel."""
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
sys.path.insert(0, str(ROOT / 'research/mature-human-rewrite-continuation'))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from models.foot_contact.geometry import foot_measurements, support_indices, classify_contact_transitions, STICK, SLIDE
from utils.motion_process import recover_from_ric
from raw_ema_contact_sensitivity import intervention_states
import evaluate_contact_conditioning as audit

INDICES = [0, 2, 3, 5, 9, 10, 29, 42, 48, 63, 67, 72, 91, 96, 121, 128,
           131, 134, 140, 155, 157, 182, 183, 202, 216, 244, 250, 251, 252, 253, 254, 255]
SEEDS = (2026121501, 2026121502)
PLANS = ('posterior', 'shift_plus_one_token', 'left_right_swap', 'stick_slide_swap')


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def padded_world(pred_latents, ae, mean, std):
    pred = ae.decode(pred_latents).detach().cpu().numpy().astype(np.float32)
    ric = pred * std[None, None] + mean[None, None]
    world = recover_from_ric(torch.as_tensor(ric, dtype=torch.float32), 22).numpy()
    if world.shape[1] < 196:
        world = np.pad(world, ((0, 0), (0, 196-world.shape[1]), (0, 0), (0, 0)), mode='edge')
    return world[:, :196]


def foot_state_speeds(world, states, geometry, lengths):
    w = torch.as_tensor(world, dtype=torch.float32)
    st = torch.as_tensor(states, dtype=torch.long)
    geom = torch.as_tensor(geometry, dtype=torch.float32).reshape(len(world)*2, 6)
    ankle = w[:, :, [7, 8]].transpose(1, 2).reshape(len(world)*2, 196, 3)
    toe = w[:, :, [10, 11]].transpose(1, 2).reshape(len(world)*2, 196, 3)
    points, _, _ = foot_measurements(ankle, toe, geom)
    points = points.reshape(len(world), 2, 196, 3, 3)
    idx = support_indices(st)
    support = points.gather(3, idx[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
    speed = torch.diff(support[..., [0, 2]], dim=2).norm(dim=-1) * 20.0
    edge_class = classify_contact_transitions(st[..., :-1], st[..., 1:])
    rows = []
    for i, length in enumerate(lengths):
        nedge = int(length)-1
        row = {}
        for side, side_name in enumerate(('left', 'right')):
            valid = edge_class[i, side, :nedge]
            for label, category in (('stick', STICK), ('slide', SLIDE)):
                mask = valid == category
                row[f'{side_name}_{label}_support_speed_m_s'] = (
                    float(speed[i, side, :nedge][mask].mean()) if mask.any() else None)
        rows.append(row)
    return rows, speed, edge_class


def bootstrap(values, seed):
    d = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if not len(d):
        return {'n': 0, 'mean': None, 'ci95': [None, None]}
    boot = d[np.random.default_rng(seed).integers(0, len(d), (20000, len(d)))].mean(1)
    return {'n': int(len(d)), 'mean': float(d.mean()),
            'ci95': [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--panel-dir', type=Path, required=True)
    p.add_argument('--out-json', type=Path, required=True)
    p.add_argument('--motion-out', type=Path, required=True)
    p.add_argument('--device', default='cuda:1')
    a = p.parse_args()
    os.chdir('/home/sogang/jaehoon/MARDM')
    device = torch.device(a.device); torch.cuda.set_device(device); torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    panel_path = a.panel_dir / 'panel_A2_2000.npz'
    posterior_path = a.panel_dir / 'posterior_plans_2000.npz'
    with np.load(panel_path, allow_pickle=False) as z:
        panel = {k: z[k].copy() for k in z.files}
    with np.load(posterior_path, allow_pickle=False) as z:
        states_all = z['states']; geometry_all = z['geometry']
    idx = np.asarray(INDICES, dtype=int)
    captions = panel['captions'][idx].tolist()
    lengths = panel['lengths'][idx].astype(np.int64)
    geometry = torch.as_tensor(geometry_all[idx], device=device, dtype=torch.float32)
    original_states = torch.as_tensor(states_all[idx], device=device, dtype=torch.long)
    variants = intervention_states(original_states, torch.as_tensor(lengths, device=device))
    if not np.array_equal(panel['states'][idx], states_all[idx]):
        raise RuntimeError('saved posterior plans differ from the selected A2 evaluation panel')
    if not np.array_equal(panel['geometry'][idx], geometry_all[idx]):
        raise RuntimeError('saved posterior geometry differs from the selected A2 evaluation panel')
    ema_audit = json.loads((ROOT / 'research/mature-human-rewrite-continuation/results/prior_posterior_contact_step_2000.json').read_text())
    height_tol = 2 * float(ema_audit['contact_height_sd_m'])

    normalizer = Path('/home/sogang/jaehoon/MARDM/datasets/HumanML3D')
    train_mean = np.load(normalizer / 'Mean.npy').astype(np.float32)
    train_std = np.load(normalizer / 'Std.npy').astype(np.float32)
    ae_path = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
    ae = AE_models['AE_Model'](input_width=67)
    ae_ck = torch.load(str(ae_path), map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ck['ae'], strict=True); ae.to(device).eval()
    model = MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width, cond_mode='text',
        temporal_stride=ae.temporal_stride, contact_model=ContactModel()).to(device).eval()
    generated = {}
    records = []
    ckpt_hashes = {}
    for arm in ('A', 'B'):
        subdir = 'reconstruction' if arm == 'A' else 'physics_c_0.0003890523122530724'
        checkpoint = a.root / subdir / 'step_2000.pt'
        ckpt_hashes[arm] = sha256(checkpoint)
        ck = torch.load(str(checkpoint), map_location='cpu', weights_only=False, mmap=True)
        for weight_name, state_key in (('raw', 'mardm'), ('ema', 'ema_mardm')):
            missing, unexpected = model.load_state_dict(ck[state_key], strict=False)
            if unexpected or any(not k.startswith('clip_model.') for k in missing):
                raise RuntimeError(f'checkpoint mismatch: {missing}, {unexpected}')
            model.eval()
            for seed in SEEDS:
                for plan in PLANS:
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                    m_lens = torch.as_tensor(lengths // 4, device=device, dtype=torch.long)
                    cond_states = variants[plan]
                    with torch.no_grad():
                        pred_latents = model.generate(captions, m_lens, 18, 1.0,
                            geometry=geometry, contact_states=cond_states, temperature=1.0)
                        world = padded_world(pred_latents, ae, train_mean, train_std)
                    generated[(arm, weight_name, seed, plan)] = world
                    raw_panel = {'world': world, 'gt_world': panel['gt_world'][idx], 'states': cond_states.cpu().numpy(),
                                 'geometry': geometry.cpu().numpy(), 'lengths': lengths}
                    indep = audit.independent_metrics(world, raw_panel['geometry'], lengths, height_tol)
                    plan_metrics = audit.extra_plan_metrics(world, raw_panel['states'], raw_panel['geometry'], lengths)
                    foot_rows, _, _ = foot_state_speeds(world, raw_panel['states'], raw_panel['geometry'], lengths)
                    for i in range(len(idx)):
                        records.append({'panel_index': int(idx[i]), 'caption': captions[i], 'length': int(lengths[i]),
                            'arm': arm, 'weights': weight_name, 'seed': seed, 'plan': plan,
                            **indep[i], **plan_metrics[i], **foot_rows[i]})
        del ck
    # Local SLIDE->STICK test on the same original-SLIDE edges, preserving support region.
    local = []
    for arm in ('A', 'B'):
        for weight_name in ('raw', 'ema'):
            for seed in SEEDS:
                base = generated[(arm, weight_name, seed, 'posterior')]
                swapped = generated[(arm, weight_name, seed, 'stick_slide_swap')]
                _, base_speed, base_class = foot_state_speeds(base, variants['posterior'].cpu().numpy(),
                                                               geometry.cpu().numpy(), lengths)
                _, swap_speed, _ = foot_state_speeds(swapped, variants['stick_slide_swap'].cpu().numpy(),
                                                      geometry.cpu().numpy(), lengths)
                for i in range(len(idx)):
                    for side in range(2):
                        nedge = int(lengths[i])-1
                        orig_slide = base_class[i, side, :nedge] == SLIDE
                        orig_stick = base_class[i, side, :nedge] == STICK
                        for source, mask in (('original_slide_now_stick', orig_slide),
                                             ('original_stick_now_slide', orig_stick)):
                            if mask.any():
                                local.append({'panel_index': int(idx[i]), 'arm': arm, 'weights': weight_name,
                                    'seed': seed, 'side': ('left', 'right')[side], 'affected_edges': source,
                                    'original_plan_support_speed_m_s': float(base_speed[i, side, :nedge][mask].mean()),
                                    'swapped_plan_support_speed_m_s': float(swap_speed[i, side, :nedge][mask].mean()),
                                    'swapped_minus_original_m_s': float((swap_speed[i, side, :nedge][mask] - base_speed[i, side, :nedge][mask]).mean())})
    local_by = {}
    for arm in ('A', 'B'):
        for weight_name in ('raw', 'ema'):
            for source in ('original_slide_now_stick', 'original_stick_now_slide'):
                subset = [x for x in local if x['arm']==arm and x['weights']==weight_name and x['affected_edges']==source]
                per_source = {}
                for row in subset:
                    per_source.setdefault(row['panel_index'], []).append(row['swapped_minus_original_m_s'])
                local_by[f'{arm}_{weight_name}_{source}'] = bootstrap([float(np.mean(v)) for v in per_source.values()], 62000+len(local_by))
    summary = {}
    for arm in ('A','B'):
        for weight_name in ('raw','ema'):
            for plan in PLANS:
                subset = [x for x in records if x['arm']==arm and x['weights']==weight_name and x['plan']==plan]
                per_source = {}
                for row in subset:
                    per_source.setdefault(row['panel_index'], []).append(row)
                summary[f'{arm}_{weight_name}_{plan}'] = {k: bootstrap([float(np.mean([r[k] for r in v if r.get(k) is not None]))
                                                                        if any(r.get(k) is not None for r in v) else None
                                                                        for v in per_source.values()], 63000+len(summary))
                    for k in ('near_ground_support_speed_m_s','near_ground_low_frequency_speed_m_s',
                              'near_ground_high_frequency_jitter_rms_m_s',
                              'prescribed_stick_interval_mean_net_displacement_m','prescribed_stick_interval_mean_path_length_m',
                              'root_travel_m','sustained_root_speed_m_s',
                              'root_relative_joint_speed_m_s','root_relative_joint_rom_m','airborne_foot_speed_m_s',
                              'airborne_clearance_m','ground_penetration_mean_m','ground_contact_coverage',
                              'left_stick_support_speed_m_s','right_stick_support_speed_m_s',
                              'left_slide_support_speed_m_s','right_slide_support_speed_m_s')}
    a.motion_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.motion_out, indices=idx, captions=np.asarray(captions, dtype='U'), lengths=lengths,
        **{f'{arm}_{weight}_{seed}_{plan}': arr for (arm,weight,seed,plan),arr in generated.items()})
    result = {'step': 2000, 'source_panel': str(panel_path), 'source_panel_sha256': sha256(panel_path),
        'posterior_plan_sha256': sha256(posterior_path), 'ae_sha256': sha256(ae_path), 'checkpoint_sha256': ckpt_hashes,
        'panel_indices': INDICES, 'seeds': list(SEEDS), 'plans': list(PLANS), 'cfg': 1.0, 'mar_iterations': 18,
        'ddpm_steps': 50, 'temperature': 1.0, 'summary': summary,
        'local_stick_slide_switch': local_by, 'per_motion': records, 'local_per_motion': local,
        'motion_arrays': str(a.motion_out)}
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    with a.out_json.with_suffix('.csv').open('w', newline='') as f:
        fields = list(records[0].keys()); w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(records)
    print(json.dumps({'motions': len(idx), 'seeds': list(SEEDS), 'records': len(records),
                      'arrays': str(a.motion_out), 'summary': str(a.out_json)}, indent=2))


if __name__ == '__main__':
    main()
