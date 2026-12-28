"""Four-way prior/posterior contact-conditioning audit on the fixed panel."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/mature-human-rewrite-continuation'))
import evaluate_contact_panel as contact
from models.foot_contact import ContactModel
from models.foot_contact.geometry import foot_measurements, support_indices, classify_contact_transitions, STICK, SLIDE

FPS = 20.0
INDEPENDENT = (
    'near_ground_support_speed_m_s', 'near_ground_low_frequency_speed_m_s',
    'near_ground_high_frequency_jitter_rms_m_s', 'near_ground_edge_count',
    'near_ground_interval_count', 'near_ground_interval_net_displacement_m',
    'near_ground_interval_path_length_m', 'ground_penetration_mean_m',
    'ground_penetration_frequency', 'ground_contact_coverage', 'root_speed_m_s',
    'root_travel_m', 'root_displacement_m', 'sustained_root_speed_m_s',
    'high_frequency_root_velocity_rms_m_s', 'root_relative_joint_speed_m_s',
    'root_relative_joint_rom_m', 'airborne_foot_speed_m_s', 'airborne_clearance_m',
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def independent_metrics(world, geometry, lengths, height_tol):
    """Physical measures selected by geometry, never by contact labels or speed."""
    b, frames = world.shape[:2]
    w = torch.as_tensor(world, dtype=torch.float32)
    lens = torch.as_tensor(lengths, dtype=torch.long)
    geom = torch.as_tensor(geometry, dtype=torch.float32).reshape(b * 2, 6)
    ankle = w[:, :, [7, 8]].transpose(1, 2).reshape(b * 2, frames, 3)
    toe = w[:, :, [10, 11]].transpose(1, 2).reshape(b * 2, frames, 3)
    points, _, _ = foot_measurements(ankle, toe, geom)
    points = points.reshape(b, 2, frames, 3, 3)
    low_id = points[..., 1].argmin(-1)
    low = points.gather(3, low_id[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
    low_y = low[..., 1]
    valid = torch.arange(frames)[None, None] < lens[:, None, None]
    near = (low_y.abs() <= height_tol) & valid
    air = (low_y > height_tol) & valid
    point_vel = torch.diff(points, dim=2) * FPS
    pair_support_id = (points[:, :, :-1, :, 1] + points[:, :, 1:, :, 1]).argmin(-1)
    support_vel = point_vel.gather(3, pair_support_id[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)[..., [0, 2]]
    support_speed = support_vel.norm(dim=-1)
    root_vel = torch.diff(w[:, :, 0, [0, 2]], dim=1) * FPS
    root_smooth = F.avg_pool1d(root_vel.transpose(1, 2), 5, 1, 2, count_include_pad=False).transpose(1, 2)
    root_speed = root_vel.norm(dim=-1)
    root_hf = root_vel - root_smooth
    relative = w - w[:, :, 0:1]
    relative_vel = torch.diff(relative, dim=1) * FPS
    ankles_toes = w[:, :, [7, 8, 10, 11]]
    foot_vel = torch.diff(ankles_toes, dim=1) * FPS
    bone_ground = torch.relu(-points[..., 1])
    rows = []
    for i in range(b):
        n = int(lens[i]); edge_valid = torch.arange(frames - 1) < n - 1
        near_edges = near[i, :, :-1] & near[i, :, 1:] & edge_valid[None]
        air_edges = air[i, :, :-1] & air[i, :, 1:] & edge_valid[None]
        vals, path, net = [], [], []
        for side in range(2):
            mask = near_edges[side].numpy().astype(bool)
            changes = np.diff(np.r_[False, mask, False].astype(np.int8))
            for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
                vals.append((start, end, side))
                interval_delta = support_vel[i, side, start:end].sum(0) / FPS
                net.append(float(interval_delta.norm()))
                path.append(float(support_vel[i, side, start:end].norm(dim=-1).sum() / FPS))
        smooth = F.avg_pool1d(support_vel[i].permute(0, 2, 1), 5, 1, 2,
                              count_include_pad=False).permute(0, 2, 1)
        nv = support_speed[i][near_edges]
        lowv = smooth.norm(dim=-1)[near_edges]
        residual = (support_vel[i] - smooth)[near_edges]
        rv = root_vel[i, :n-1]
        rs = root_smooth[i, :n-1]
        rel = relative[i, :n]
        valid_points = points[i, :, :n]
        av = foot_vel[i, :n-1][air_edges[:, :n-1].any(0)]
        air_heights = low_y[i][air[i]]
        rows.append({
            'near_ground_support_speed_m_s': float(nv.mean()) if nv.numel() else None,
            'near_ground_low_frequency_speed_m_s': float(lowv.mean()) if lowv.numel() else None,
            'near_ground_high_frequency_jitter_rms_m_s': float(residual.square().sum(-1).mean().sqrt()) if residual.numel() else None,
            'near_ground_edge_count': int(near_edges.sum()),
            'near_ground_interval_count': len(net),
            'near_ground_interval_net_displacement_m': float(np.mean(net)) if net else None,
            'near_ground_interval_path_length_m': float(np.mean(path)) if path else None,
            'ground_penetration_mean_m': float(bone_ground[i, :, :n].mean()),
            'ground_penetration_frequency': float((valid_points[..., 1] < 0).float().mean()),
            'ground_contact_coverage': float(near[i, :, :n].float().mean()),
            'root_speed_m_s': float(rv.norm(dim=-1).mean()),
            'root_travel_m': float(rv.norm(dim=-1).sum() / FPS),
            'root_displacement_m': float((w[i, n-1, 0, [0, 2]] - w[i, 0, 0, [0, 2]]).norm()),
            'sustained_root_speed_m_s': float(rs.norm(dim=-1).mean()),
            'high_frequency_root_velocity_rms_m_s': float(root_hf[i, :n-1].square().sum(-1).mean().sqrt()),
            'root_relative_joint_speed_m_s': float(relative_vel[i, :n-1, 1:].norm(dim=-1).mean()),
            'root_relative_joint_rom_m': float((torch.quantile(rel[:, 1:], .95, dim=0) - torch.quantile(rel[:, 1:], .05, dim=0)).norm(dim=-1).mean()),
            'airborne_foot_speed_m_s': float(av.norm(dim=-1).mean()) if av.numel() else None,
            'airborne_clearance_m': float(air_heights.mean()) if air_heights.numel() else None,
        })
    return rows


def extra_plan_metrics(world, states, geometry, lengths, fps=FPS):
    b, frames = world.shape[:2]
    w = torch.as_tensor(world, dtype=torch.float32)
    st = torch.as_tensor(states, dtype=torch.long)
    lens = torch.as_tensor(lengths, dtype=torch.long)
    geom = torch.as_tensor(geometry, dtype=torch.float32).reshape(b * 2, 6)
    ankle = w[:, :, [7, 8]].transpose(1, 2).reshape(b * 2, frames, 3)
    toe = w[:, :, [10, 11]].transpose(1, 2).reshape(b * 2, frames, 3)
    points, _, _ = foot_measurements(ankle, toe, geom)
    points = points.reshape(b, 2, frames, 3, 3)
    idx = support_indices(st)
    support = points.gather(3, idx[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
    transitions = classify_contact_transitions(st[..., :-1], st[..., 1:])
    rows = []
    for i in range(b):
        n = int(lens[i]); valid_edges = torch.arange(frames - 1) < n - 1
        edge = transitions[i, :, :n-1]
        sticks = edge == STICK; slides = edge == SLIDE
        intervals = []
        for side in range(2):
            mask = sticks[side].cpu().numpy().astype(bool)
            changes = np.diff(np.r_[False, mask, False].astype(np.int8))
            for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
                disp = support[i, side, end, [0, 2]] - support[i, side, start, [0, 2]]
                path = torch.diff(support[i, side, start:end+1, [0, 2]], dim=0).norm(dim=-1).sum()
                intervals.append((float(disp.norm()), float(path), (end-start)/fps))
        count = int(st[i, :, :n].numel())
        edge_count = int(valid_edges[:n-1].sum()) * 2
        rows.append({
            'prescribed_air_occupancy': float((st[i, :, :n] == 0).float().mean()),
            'prescribed_stick_edge_occupancy': float(sticks.sum() / max(edge_count, 1)),
            'prescribed_slide_edge_occupancy': float(slides.sum() / max(edge_count, 1)),
            'prescribed_stick_interval_count': len(intervals),
            'prescribed_stick_interval_mean_duration_s': float(np.mean([x[2] for x in intervals])) if intervals else None,
            'prescribed_stick_interval_mean_path_length_m': float(np.mean([x[1] for x in intervals])) if intervals else None,
            'prescribed_stick_interval_mean_net_displacement_m': float(np.mean([x[0] for x in intervals])) if intervals else None,
        })
    return rows


def summary(rows, keys):
    out = {}
    for key in keys:
        values = np.asarray([r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])], dtype=np.float64)
        out[key] = {'n': int(len(values)), 'mean': float(values.mean()) if len(values) else None,
                    'median': float(np.median(values)) if len(values) else None,
                    'p05': float(np.quantile(values, .05)) if len(values) else None,
                    'p95': float(np.quantile(values, .95)) if len(values) else None}
    return out


def contrast(left, right, key, seed):
    pairs = [(x.get(key), y.get(key)) for x, y in zip(left, right)
             if x.get(key) is not None and y.get(key) is not None
             and np.isfinite(x[key]) and np.isfinite(y[key])]
    if not pairs:
        return {'n': 0, 'difference': None, 'ci95': [None, None]}
    delta = np.asarray([b-a for a, b in pairs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot = delta[rng.integers(0, len(delta), (20000, len(delta)))].mean(1)
    return {'n': len(delta), 'difference': float(delta.mean()),
            'ci95': [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--step', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--weights', choices=('ema', 'raw'), default='ema')
    p.add_argument('--posterior', type=Path, default=Path('/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt'))
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    panel_dir = a.root / 'contact_panels'
    suffix = '_raw' if a.weights == 'raw' else ''
    names = {'A1': f'panel_A{suffix}', 'A2': f'panel_A2{suffix}',
             'B1': f'panel_B{suffix}', 'B2': f'panel_B2{suffix}'}
    arrays = {}
    for name, prefix in names.items():
        with np.load(panel_dir / f'{prefix}_{a.step:04d}.npz', allow_pickle=False) as z:
            arrays[name] = {key: z[key].copy() for key in z.files}
    base = arrays['A1']
    for name, x in arrays.items():
        for key in ('gt_world', 'geometry', 'lengths', 'text_features', 'captions'):
            if not np.array_equal(base[key], x[key]):
                raise RuntimeError(f'{name} does not match A1 for {key}')
    plan_states = {'prior': arrays['A1']['states'], 'posterior': arrays['A2']['states']}
    if not np.array_equal(plan_states['prior'], arrays['B1']['states']):
        raise RuntimeError('A1/B1 prior plans differ')
    if not np.array_equal(plan_states['posterior'], arrays['B2']['states']):
        raise RuntimeError('A2/B2 posterior plans differ')

    device = torch.device(a.device)
    post = ContactModel()
    post.load_state_dict(torch.load(a.posterior, map_location='cpu', weights_only=True)['state_dict'], strict=True)
    post.to(device).eval()
    sd = float(post.observation_likelihood.scales()['contact_height_sd'].detach().cpu())
    speed_sd = float(post.observation_likelihood.scales()['stick_speed_sd'].detach().cpu())
    inferred = {name: contact.posterior_map(post, x['world'], x['geometry'], x['lengths'], x['text_features'], device)
                for name, x in arrays.items()}

    plan_rows = {}; independent = {}; gt_independent = {}
    for mult in (1.0, 2.0):
        tolerance = f'height_tol_{mult:g}sd'
        independent[tolerance] = {}; plan_rows[tolerance] = {}
        for name, x in arrays.items():
            independent[tolerance][name] = independent_metrics(x['world'], x['geometry'], x['lengths'], mult*sd)
            for plan, states in plan_states.items():
                rows = contact.motion_metrics(x['world'], states, x['geometry'], x['lengths'], inferred[name], mult*sd, 2*speed_sd)
                extra = extra_plan_metrics(x['world'], states, x['geometry'], x['lengths'])
                plan_rows[tolerance][f'{name}|{plan}'] = [{**r, **q} for r, q in zip(rows, extra)]
        gt_independent[tolerance] = independent_metrics(base['gt_world'], base['geometry'], base['lengths'], mult*sd)
    quality_names = {'A1': f'A{suffix}', 'A2': f'A2{suffix}',
                     'B1': f'B{suffix}', 'B2': f'B2{suffix}'}
    quality = {name: json.loads((panel_dir / f'quality_{quality_names[name]}_{a.step:04d}.json').read_text())['values']
               for name in names}

    plan_keys = (*contact.METRICS,
                 'prescribed_air_occupancy', 'prescribed_stick_edge_occupancy',
                 'prescribed_slide_edge_occupancy', 'prescribed_stick_interval_count',
                 'prescribed_stick_interval_mean_duration_s', 'prescribed_stick_interval_mean_path_length_m',
                 'prescribed_stick_interval_mean_net_displacement_m')
    metric_summary = {
        'plan_independent': {tol: {name: summary(rows, INDEPENDENT) for name, rows in values.items()}
                             for tol, values in independent.items()},
        'plan_conditioned': {tol: {name: summary(rows, plan_keys) for name, rows in values.items()}
                             for tol, values in plan_rows.items()},
        'recorded_reference_plan_independent': {tol: summary(rows, INDEPENDENT)
                                                for tol, rows in gt_independent.items()}}
    contrasts = {}
    pairs = (('B1_minus_A1', 'B1', 'A1'), ('B2_minus_A2', 'B2', 'A2'),
             ('A2_minus_A1', 'A2', 'A1'), ('B2_minus_B1', 'B2', 'B1'))
    interaction = {}
    for tolerance in independent:
        for label, left, right in pairs:
            contrasts[f'{tolerance}/plan_independent/{label}'] = {
                key: contrast(independent[tolerance][right], independent[tolerance][left], key, 7321+a.step)
                for key in INDEPENDENT}
            for plan in ('prior', 'posterior'):
                contrasts[f'{tolerance}/plan_conditioned_{plan}/{label}'] = {
                    key: contrast(plan_rows[tolerance][f'{right}|{plan}'], plan_rows[tolerance][f'{left}|{plan}'], key, 7321+a.step)
                    for key in plan_keys}
        interaction[tolerance] = {}
        for key in INDEPENDENT:
            vals = []
            for a1, a2, b1, b2 in zip(independent[tolerance]['A1'], independent[tolerance]['A2'], independent[tolerance]['B1'], independent[tolerance]['B2']):
                if all(x.get(key) is not None and np.isfinite(x[key]) for x in (a1, a2, b1, b2)):
                    vals.append((b2[key]-a2[key])-(b1[key]-a1[key]))
            d = np.asarray(vals, dtype=np.float64)
            if len(d):
                boot = d[np.random.default_rng(7321+a.step).integers(0, len(d), (20000, len(d)))].mean(1)
                interaction[tolerance][key] = {'n': int(len(d)), 'difference_in_differences': float(d.mean()),
                                               'ci95': [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}
            else:
                interaction[tolerance][key] = {'n': 0, 'difference_in_differences': None, 'ci95': [None, None]}
    checkpoint_paths = {name: a.root / ('reconstruction' if name.startswith('A') else 'physics_c_0.0003890523122530724') / f'step_{a.step:04d}.pt' for name in names}
    posterior_plans = panel_dir / f'posterior_plans_{a.step:04d}.npz'
    result = dict(step=a.step, weights=a.weights,
        checkpoint_paths={name: str(path) for name, path in checkpoint_paths.items()},
        checkpoint_sha256={name: sha256(path) for name, path in checkpoint_paths.items()},
        contact_plan_posterior=str(a.posterior), contact_posterior_sha256=sha256(a.posterior),
        posterior_plan_file=str(posterior_plans), posterior_plan_sha256=sha256(posterior_plans),
        contact_height_sd_m=sd, sticking_speed_sd_m_s=speed_sd,
        plan_independent_height_tolerance='1 SD and 2 SD; each edge uses one support point selected from paired endpoint heights, with no velocity threshold',
        generation=dict(seed=58021,cfg=1.0,temperature=1.0,mar_iterations=18,ddpm_steps=50,
                        same_eval_panel=True,posterior_plan_seed=71000,
                        random_stream='prior sampler runs in every condition before optional plan replacement; generation RNG consumption is unchanged'),
        quality=quality, summaries=metric_summary, paired_contrasts=contrasts,
        primary_interaction_plan_independent=interaction,
        per_motion=dict(plan_independent=independent,plan_conditioned=plan_rows,
                        recorded_reference_plan_independent=gt_independent))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    fields=['motion_index','caption','condition','plan_source','metric','value']
    csv_path=a.out.with_suffix('.csv')
    with csv_path.open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for tolerance, values in independent.items():
            for name, rows in values.items():
                for i, row in enumerate(rows):
                    for key, value in row.items(): writer.writerow(dict(motion_index=i,caption=base['captions'][i],condition=name,plan_source=f'geometry_only_{tolerance}',metric=key,value=value))
        for tolerance, values in plan_rows.items():
            for key, rows in values.items():
                condition, plan = key.split('|')
                for i, row in enumerate(rows):
                    for metric, value in row.items(): writer.writerow(dict(motion_index=i,caption=base['captions'][i],condition=condition,plan_source=f'{plan}_{tolerance}',metric=metric,value=value))
    print(json.dumps({'step': a.step, 'out': str(a.out), 'motions': len(base['lengths']),
                      'independent_metrics': len(INDEPENDENT), 'plan_metrics': len(plan_keys)}, indent=2))


if __name__ == '__main__':
    main()
