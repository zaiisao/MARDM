"""Source-cluster analysis for matched Stage 6 intervention outputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from models.foot_contact.geometry import foot_measurements, support_indices
import run
from evaluate_controlled import PANEL, SEEDS


GROUND_TOLERANCE_M = 2 * 0.020287618041038513


def motion_features(world, states, geometry):
    world_t = torch.as_tensor(world, dtype=torch.float32)
    states_t = torch.as_tensor(states, dtype=torch.long)
    geometry_t = torch.as_tensor(geometry, dtype=torch.float32).reshape(-1, 2, 6)
    count, frames = world_t.shape[:2]
    ankle = world_t[:, :, [7, 8]].transpose(1, 2).reshape(count * 2, frames, 3)
    toe = world_t[:, :, [10, 11]].transpose(1, 2).reshape(count * 2, frames, 3)
    points, _, _ = foot_measurements(ankle, toe, geometry_t.reshape(count * 2, 6))
    points = points.reshape(count, 2, frames, 3, 3)
    support_index = support_indices(states_t)
    support = points.gather(
        3, support_index[..., None, None].expand(-1, -1, -1, 1, 3)
    ).squeeze(3).numpy()
    ankle_np = world[:, :, [7, 8], :].transpose(0, 2, 1, 3)
    toe_np = world[:, :, [10, 11], :].transpose(0, 2, 1, 3)
    foot_vel = np.stack((np.diff(ankle_np, axis=2), np.diff(toe_np, axis=2)), axis=3) * 20.0
    root = world[:, :, 0, :]
    root_vel = np.diff(root, axis=1) * 20.0
    support_vel = np.diff(support, axis=2) * 20.0
    nonfoot_joints = [j for j in range(world.shape[2]) if j not in (0, 7, 8, 10, 11)]
    nonfoot_vel = np.diff(world[:, :, nonfoot_joints, :], axis=1) * 20.0
    return {
        'support': support, 'support_vel': support_vel, 'foot_vel': foot_vel,
        'root_vel': root_vel, 'nonfoot_vel': nonfoot_vel,
    }


def scalar_metrics(features, source, side, start, end, length):
    edges = np.arange(start, end - 1, dtype=np.int64)
    all_edges = np.arange(max(0, length - 1), dtype=np.int64)
    outside = np.setdiff1d(all_edges, edges, assume_unique=True)
    opposite = 1 - side
    support = features['support'][source]
    sv = features['support_vel'][source]
    fv = features['foot_vel'][source]
    rv = features['root_vel'][source]
    nf = features['nonfoot_vel'][source]

    def horizontal(v):
        return np.linalg.norm(v[..., [0, 2]], axis=-1)

    def mean(values, ids):
        return float(np.mean(values[ids])) if len(ids) else None

    target_relative = np.linalg.norm(fv[side, edges] - rv[edges, None, :], axis=-1)
    opposite_relative = np.linalg.norm(fv[opposite, edges] - rv[edges, None, :], axis=-1)
    heights = support[side, start:end, 1]
    result = {
        'target_support_horizontal_speed_m_s': mean(horizontal(sv[side]), edges),
        'opposite_support_horizontal_speed_m_s': mean(horizontal(sv[opposite]), edges),
        'target_ankle_toe_horizontal_speed_m_s': mean(horizontal(fv[side]), edges),
        'target_ankle_toe_abs_vertical_speed_m_s': mean(np.abs(fv[side, :, :, 1]), edges),
        'target_ankle_toe_3d_speed_m_s': mean(np.linalg.norm(fv[side], axis=-1), edges),
        'target_root_relative_3d_speed_m_s': float(target_relative.mean()),
        'opposite_root_relative_3d_speed_m_s': float(opposite_relative.mean()),
        'root_horizontal_speed_m_s': mean(horizontal(rv), edges),
        'root_travel_m': float(horizontal(rv[edges]).sum() / 20.0) if len(edges) else None,
        'nonfoot_3d_speed_m_s': mean(np.linalg.norm(nf, axis=-1).mean(axis=-1), edges),
        'outside_root_horizontal_speed_m_s': mean(horizontal(rv), outside),
        'outside_nonfoot_3d_speed_m_s': mean(np.linalg.norm(nf, axis=-1).mean(axis=-1), outside),
        'target_support_net_displacement_m': float(np.linalg.norm((support[side, end - 1] - support[side, start])[[0, 2]])),
        'target_support_height_m': float(heights.mean()),
        'target_penetration_rate': float((heights < 0).mean()),
        'target_penetration_depth_m': float(np.maximum(-heights, 0).mean()),
        'target_grounded_fraction': float((np.abs(heights) <= GROUND_TOLERANCE_M).mean()),
    }
    result['target_mean_ankle_toe_speed_m_s'] = mean(np.linalg.norm(fv[side], axis=-1), edges)
    result['opposite_mean_ankle_toe_speed_m_s'] = mean(np.linalg.norm(fv[opposite], axis=-1), edges)
    return result


def read_world(path, arm):
    archive = np.load(path, allow_pickle=False)
    return {(condition, seed): archive[f'{condition}_{seed}'] for condition in ('original', 'localized') for seed in SEEDS}


def rows_for_step(step):
    panel = np.load(PANEL, allow_pickle=False)
    episodes = json.loads(panel['episode_metadata'].item())
    rows = []
    for arm in ('A', 'B', 'C', 'D'):
        path = run.OUTPUT / 'results' / f'step_{step:04d}' / f'arm_{arm}_world.npz'
        worlds = read_world(path, arm)
        for seed in SEEDS:
            for condition in ('original', 'localized'):
                state_name = condition + '_states'
                features = motion_features(worlds[(condition, seed)], panel[state_name], panel['geometry'])
                for episode in episodes:
                    i = episode['local_row']
                    metrics = scalar_metrics(
                        features, i, episode['side'], episode['start_frame'],
                        episode['end_frame_exclusive'], int(panel['lengths'][i]),
                    )
                    rows.append({
                        'arm': arm, 'source_index': int(panel['indices'][i]), 'local_row': i,
                        'direction': episode['direction'], 'target_side': episode['side'],
                        'start_frame': episode['start_frame'], 'end_frame_exclusive': episode['end_frame_exclusive'],
                        'seed': seed, 'condition': condition, **metrics,
                    })
    by_key = {(r['arm'], r['source_index'], r['seed'], r['condition']): r for r in rows}
    paired = []
    metrics = [k for k in rows[0] if k.endswith('_m_s') or k.endswith('_m') or k.endswith('_rate') or k.endswith('_fraction')]
    for arm in ('A', 'B', 'C', 'D'):
        for episode in episodes:
            i = episode['local_row']
            source = int(panel['indices'][i])
            seed_rows = []
            for seed in SEEDS:
                original = by_key[(arm, source, seed, 'original')]
                localized = by_key[(arm, source, seed, 'localized')]
                row = {
                    'arm': arm, 'source_index': source, 'local_row': i,
                    'direction': episode['direction'], 'target_side': episode['side'], 'seed': seed,
                }
                for metric in metrics:
                    a, b = original.get(metric), localized.get(metric)
                    if a is not None and b is not None:
                        row[metric + '_original'] = a
                        row[metric + '_localized'] = b
                        row[metric + '_change'] = b - a
                row['target_abs_response_exceeds_opposite'] = float(
                    abs(row.get('target_support_horizontal_speed_m_s_change', 0.0))
                    > abs(row.get('opposite_support_horizontal_speed_m_s_change', 0.0))
                )
                seed_rows.append(row)
                paired.append(row)
            avg = {
                'arm': arm, 'source_index': source, 'local_row': i,
                'direction': episode['direction'], 'target_side': episode['side'], 'seed': 'mean',
            }
            for metric in metrics:
                vals = [x.get(metric + '_change') for x in seed_rows if x.get(metric + '_change') is not None]
                if vals:
                    avg[metric + '_change'] = float(np.mean(vals))
            avg['target_abs_response_exceeds_opposite'] = float(np.mean(
                [r['target_abs_response_exceeds_opposite'] for r in seed_rows]
            ))
            paired.append(avg)
    return rows, paired


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(values, rng, draws=10000):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None, None
    samples = values[rng.integers(len(values), size=(draws, len(values)))].mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def analyze(step):
    raw, paired = rows_for_step(step)
    out = run.OUTPUT / 'results' / f'step_{step:04d}'
    write_csv(out / 'per_seed.csv', raw)
    write_csv(out / 'per_source.csv', [r for r in paired if r['seed'] == 'mean'])
    metrics = [k for k in paired[0] if k.endswith('_change')]
    rng = np.random.default_rng(2026122102 + step)
    summary = []
    factorial = []
    for direction in ('stick_to_slide', 'slide_to_stick'):
        for metric in metrics + ['target_abs_response_exceeds_opposite']:
            values = {}
            for arm in ('A', 'B', 'C', 'D'):
                rows = [r for r in paired if r['seed'] == 'mean' and r['direction'] == direction and r['arm'] == arm]
                values[arm] = {r['source_index']: float(r.get(metric, r.get(metric + '_change'))) for r in rows
                               if r.get(metric, r.get(metric + '_change')) is not None}
                arr = np.asarray(list(values[arm].values()), dtype=np.float64)
                low, high = bootstrap(arr, rng)
                summary.append({
                    'direction': direction, 'metric': metric, 'arm': arm, 'n_sources': len(arr),
                    'mean': float(arr.mean()) if len(arr) else None,
                    'median': float(np.median(arr)) if len(arr) else None,
                    'ci95_low': low, 'ci95_high': high,
                    'wins_positive': int((arr > 0).sum()), 'losses_negative': int((arr < 0).sum()),
                })
            common = sorted(set.intersection(*(set(values[a]) for a in ('A', 'B', 'C', 'D'))))
            if not common:
                continue
            arrs = {a: np.asarray([values[a][i] for i in common]) for a in ('A', 'B', 'C', 'D')}
            contrasts = {
                'MAR_without_pair': arrs['B'] - arrs['A'],
                'MAR_with_pair': arrs['D'] - arrs['C'],
                'paired_without_MAR': arrs['C'] - arrs['A'],
                'paired_with_MAR': arrs['D'] - arrs['B'],
                'interaction': arrs['D'] - arrs['C'] - arrs['B'] + arrs['A'],
                'MAR_main_effect': ((arrs['B'] - arrs['A']) + (arrs['D'] - arrs['C'])) / 2,
                'paired_main_effect': ((arrs['C'] - arrs['A']) + (arrs['D'] - arrs['B'])) / 2,
            }
            for name, vals in contrasts.items():
                low, high = bootstrap(vals, rng)
                loo = [float(np.delete(vals, j).mean()) for j in range(len(vals)) if len(vals) > 1]
                without_67 = [vals[j] for j, source in enumerate(common) if source != 67]
                ci67 = bootstrap(without_67, rng)
                factorial.append({
                    'direction': direction, 'metric': metric, 'contrast': name, 'n_sources': len(vals),
                    'mean': float(vals.mean()), 'median': float(np.median(vals)),
                    'ci95_low': low, 'ci95_high': high,
                    'wins_positive': int((vals > 0).sum()), 'losses_negative': int((vals < 0).sum()),
                    'without_index_67_mean': float(np.mean(without_67)) if without_67 else None,
                    'without_index_67_ci95_low': ci67[0], 'without_index_67_ci95_high': ci67[1],
                    'leave_one_source_out_min': min(loo) if loo else None,
                    'leave_one_source_out_max': max(loo) if loo else None,
                })
    write_csv(out / 'arm_summary.csv', summary)
    write_csv(out / 'factorial_summary.csv', factorial)
    return {'step': step, 'per_seed_rows': len(raw), 'per_source_rows': len([r for r in paired if r['seed'] == 'mean']),
            'factorial_rows': len(factorial), 'panel_sha256': run.sha256(PANEL)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.step), indent=2))
