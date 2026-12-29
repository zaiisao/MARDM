"""Corrected per-foot audit of the exact 256-motion quality generations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from models.foot_contact.geometry import foot_measurements, support_indices
import run

FPS = 20.0


def summarize_motion(world, states, geometry, lengths):
    n, frames = world.shape[:2]
    wt = torch.as_tensor(world, dtype=torch.float32)
    st = torch.as_tensor(states, dtype=torch.long)
    gt = torch.as_tensor(geometry, dtype=torch.float32).reshape(n * 2, 6)
    ankle = wt[:, :, [7, 8]].transpose(1, 2).reshape(n * 2, frames, 3)
    toe = wt[:, :, [10, 11]].transpose(1, 2).reshape(n * 2, frames, 3)
    points, _, _ = foot_measurements(ankle, toe, gt)
    points = points.reshape(n, 2, frames, 3, 3)
    support_ids = support_indices(st)
    support = points.gather(3, support_ids[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3).numpy()
    points = points.numpy()
    ankle = wt[:, :, [7, 8], :].permute(0, 2, 1, 3).numpy()
    toe = wt[:, :, [10, 11], :].permute(0, 2, 1, 3).numpy()
    root = wt[:, :, 0].numpy()
    out = []
    for i, length in enumerate(lengths):
        length = int(length)
        row = {}
        state = states[i, :, :length]
        cat = np.where(np.isin(state, [1, 3, 5]), 1,
                       np.where(np.isin(state, [2, 4, 6]), 2, 0))
        support_v = np.diff(support[i, :, :length], axis=1) * FPS
        ankle_v = np.diff(ankle[i, :, :length], axis=1) * FPS
        toe_v = np.diff(toe[i, :, :length], axis=1) * FPS
        root_v = np.diff(root[i, :length], axis=0) * FPS
        foot_mask = np.ones((2, length), dtype=bool)
        for label, name in ((1, 'stick'), (2, 'slide'), (0, 'air')):
            edge = (cat[:, :-1] == label) & (cat[:, 1:] == label)
            frame = cat == label
            for side in range(2):
                ev = edge[side]
                fv = frame[side]
                av, tv, sv = ankle_v[side], toe_v[side], support_v[side]
                def avg(x, mask):
                    values = x[mask]
                    return float(np.mean(values)) if len(values) else None
                row[f'{name}_side{side}_frames'] = int(fv.sum())
                row[f'{name}_side{side}_edges'] = int(ev.sum())
                row[f'{name}_side{side}_ankle_horizontal_m_s'] = avg(np.linalg.norm(av[:, [0, 2]], axis=-1), ev)
                row[f'{name}_side{side}_toe_horizontal_m_s'] = avg(np.linalg.norm(tv[:, [0, 2]], axis=-1), ev)
                row[f'{name}_side{side}_ankle_abs_vertical_m_s'] = avg(np.abs(av[:, 1]), ev)
                row[f'{name}_side{side}_toe_abs_vertical_m_s'] = avg(np.abs(tv[:, 1]), ev)
                row[f'{name}_side{side}_ankle_3d_m_s'] = avg(np.linalg.norm(av, axis=-1), ev)
                row[f'{name}_side{side}_toe_3d_m_s'] = avg(np.linalg.norm(tv, axis=-1), ev)
                row[f'{name}_side{side}_support_horizontal_m_s'] = avg(np.linalg.norm(sv[:, [0, 2]], axis=-1), ev)
                row[f'{name}_side{side}_support_root_relative_horizontal_m_s'] = avg(
                    np.linalg.norm((sv - root_v)[..., [0, 2]], axis=-1), ev)
                row[f'{name}_side{side}_support_3d_m_s'] = avg(np.linalg.norm(sv, axis=-1), ev)
                heights = support[i, side, :length, 1][fv]
                row[f'{name}_side{side}_support_height_m'] = float(heights.mean()) if len(heights) else None
                row[f'{name}_side{side}_penetration_rate'] = float((heights < 0).mean()) if len(heights) else None
                row[f'{name}_side{side}_penetration_depth_m'] = float(np.maximum(-heights, 0).mean()) if len(heights) else None
                row[f'{name}_side{side}_grounded_fraction_4cm'] = float((np.abs(heights) <= .040575236).mean()) if len(heights) else None
                if name == 'air':
                    low = points[i, side, :length, :, 1].min(axis=-1)[fv]
                    row[f'air_side{side}_clearance_m'] = float(low.mean()) if len(low) else None
                displacements = []
                changes = np.diff(np.r_[False, ev, False].astype(np.int8))
                starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
                for start, stop in zip(starts, ends):
                    displacements.append(float(np.linalg.norm(
                        (support[i, side, stop, [0, 2]] - support[i, side, start, [0, 2]])
                    )))
                row[f'{name}_side{side}_episode_net_displacement_m'] = float(np.mean(displacements)) if displacements else None
        mixed = (cat[0] != cat[1])
        row['mixed_fraction'] = float(mixed.mean())
        row['root_speed_m_s'] = float(np.linalg.norm(root_v[:, [0, 2]], axis=-1).mean())
        row['root_travel_m'] = float(np.linalg.norm(root_v[:, [0, 2]], axis=-1).sum() / FPS)
        other = [j for j in range(22) if j not in (0, 7, 8, 10, 11)]
        nonfoot_v = np.diff(world[i, :length, other], axis=0) * FPS
        row['nonfoot_speed_m_s'] = float(np.linalg.norm(nonfoot_v, axis=-1).mean())
        row['high_frequency_jitter_m_s2'] = float(np.linalg.norm(np.diff(nonfoot_v, axis=0) * FPS, axis=-1).mean())
        for side in range(2):
            for metric in ('support_horizontal_m_s', 'support_root_relative_horizontal_m_s'):
                stick = row[f'stick_side{side}_{metric}']
                slide, air = row[f'slide_side{side}_{metric}'], row[f'air_side{side}_{metric}']
                row[f'slide_minus_stick_side{side}_{metric}'] = (slide - stick) if slide is not None and stick is not None else None
                row[f'air_minus_stick_side{side}_{metric}'] = (air - stick) if air is not None and stick is not None else None
        out.append(row)
    return out


def ci(values, rng):
    values = np.asarray(values, dtype=np.float64)
    draws = values[rng.integers(0, len(values), (20000, len(values)))].mean(1)
    return float(values.mean()), float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def analyze(step):
    panels = {}
    for arm in ('A', 'B', 'C', 'D'):
        path = run.OUTPUT / 'results' / 'quality' / f'arm_{arm}_step_{step:04d}.npz'
        with np.load(path, allow_pickle=False) as z:
            panels[arm] = {key: z[key].copy() for key in z.files}
    reference = panels['A']
    for arm in ('B', 'C', 'D'):
        for key in ('gt_world', 'states', 'geometry', 'lengths', 'text_features', 'captions'):
            if not np.array_equal(reference[key], panels[arm][key]):
                raise RuntimeError(f'{arm} quality panel is not matched on {key}')
    rows = {}
    for arm, panel in panels.items():
        rows[arm] = summarize_motion(panel['world'], panel['states'], panel['geometry'], panel['lengths'])
    reference_rows = summarize_motion(reference['gt_world'], reference['states'],
                                     reference['geometry'], reference['lengths'])
    metrics = sorted(k for k in rows['A'][0] if not k.endswith(('_frames', '_edges')))
    summary, contrasts = [], []
    rng = np.random.default_rng(84001 + step)
    for metric in metrics:
        vals = {a: np.asarray([r[metric] if r[metric] is not None else np.nan for r in rows[a]], dtype=float) for a in rows}
        for arm in rows:
            x = vals[arm][np.isfinite(vals[arm])]
            if len(x):
                mean, low, high = ci(x, rng)
                summary.append({'metric': metric, 'arm': arm, 'n_sources': len(x), 'mean': mean,
                                'median': float(np.median(x)), 'ci95_low': low, 'ci95_high': high})
        ref = np.asarray([r[metric] if r[metric] is not None else np.nan for r in reference_rows], dtype=float)
        ref = ref[np.isfinite(ref)]
        if len(ref):
            mean, low, high = ci(ref, rng)
            summary.append({'metric': metric, 'arm': 'recorded_reference', 'n_sources': len(ref),
                            'mean': mean, 'median': float(np.median(ref)), 'ci95_low': low, 'ci95_high': high})
        pairs = {'MAR_without_pair': (vals['B'], vals['A']), 'MAR_with_pair': (vals['D'], vals['C']),
                 'paired_without_MAR': (vals['C'], vals['A']), 'paired_with_MAR': (vals['D'], vals['B']),
                 'interaction': (vals['D'] - vals['C'] - vals['B'] + vals['A'], np.zeros(len(vals['A']))),
                 'MAR_main_effect': ((vals['B'] - vals['A'] + vals['D'] - vals['C']) / 2, np.zeros(len(vals['A']))),
                 'paired_main_effect': ((vals['C'] - vals['A'] + vals['D'] - vals['B']) / 2, np.zeros(len(vals['A'])))}
        for name, (left, right) in pairs.items():
            delta = left - right
            delta = delta[np.isfinite(delta)]
            if len(delta):
                mean, low, high = ci(delta, rng)
                contrasts.append({'metric': metric, 'contrast': name, 'n_sources': len(delta), 'mean': mean,
                                  'ci95_low': low, 'ci95_high': high,
                                  'wins_positive': int((delta > 0).sum()), 'losses_negative': int((delta < 0).sum())})
    out = run.OUTPUT / 'results' / 'quality'
    per_motion = ([{'arm': arm, 'source_index': i, **row}
                   for arm in rows for i, row in enumerate(rows[arm])] +
                  [{'arm': 'recorded_reference', 'source_index': i, **row}
                   for i, row in enumerate(reference_rows)])
    for name, data in (('per_motion', per_motion),
                       ('arm_summary', summary), ('factorial_summary', contrasts)):
        with (out / f'step_{step:04d}_{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    return {'step': step, 'motions_per_arm': len(rows['A']), 'metrics': len(metrics)}


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--step', type=int, required=True)
    print(json.dumps(analyze(p.parse_args().step), indent=2))
