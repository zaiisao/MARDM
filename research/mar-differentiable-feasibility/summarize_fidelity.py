"""Paired source bootstrap for saved generated-world sampler panels (NumPy only)."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
METRICS = (
    'root_horizontal_speed_m_s', 'root_horizontal_travel_m_mean',
    'root_horizontal_displacement_m_mean', 'root_3d_speed_m_s',
    'root_high_frequency_velocity_rms_m_s', 'whole_body_joint_speed_m_s',
    'root_relative_joint_speed_m_s', 'root_relative_joint_rom_m_mean',
    'max_ground_penetration_m', 'mean_ground_penetration_m',
    'support_height_ground_mean_m', 'airborne_support_height_mean_m',
    'stick_support_horizontal_speed_m_s', 'slide_support_horizontal_speed_m_s',
    'air_ankle_toe_speed_m_s',
)


def load_panels():
    panels = {}
    for path in RESULTS.glob('panel*.json'):
        d = json.loads(path.read_text())
        if d.get('batch') != 32 or not d.get('generated_array_path'):
            continue
        key = (d['outer'], d['inner'], d['method'], d['weights'])
        # Keep the latest run for each configuration.
        if key in panels and panels[key][0]['run_id'] > d['run_id']:
            continue
        panels[key] = (d, path)
    return panels


def main():
    timing_rows = list(csv.DictReader((RESULTS/'runtime_memory.csv').open()))
    groups = {}
    fields = ('weights','batch','frames','outer','inner','method','contact_source','trim','activation_checkpoint')
    for row in timing_rows:
        if row.get('phase') != 'measured' or row.get('kind') != 'differentiable_generation':
            continue
        key = tuple(row.get(k, '') for k in fields)
        groups.setdefault(key, []).append(row)
    timing_summary = []
    for key, values in sorted(groups.items()):
        row = dict(zip(fields, key)); row['repetitions'] = len(values)
        for metric in ('forward_seconds','backward_seconds','total_seconds','motions_per_second',
                       'peak_allocated_mib','peak_reserved_mib','native_reference_seconds'):
            nums = [float(v[metric]) for v in values if v.get(metric)]
            row['median_'+metric] = float(np.median(nums)) if nums else None
            if metric in ('peak_allocated_mib','peak_reserved_mib'):
                row['max_'+metric] = float(np.max(nums)) if nums else None
        timing_summary.append(row)
    if timing_summary:
        with (RESULTS/'runtime_medians.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(timing_summary[0]), lineterminator='\n')
            writer.writeheader(); writer.writerows(timing_summary)

    panels = load_panels()
    expected = [0,2,3,5,9,10,29,42,48,63,67,72,91,96,121,128,
                131,134,140,155,157,182,183,202,216,244,250,251,252,253,254,255]
    if len(panels) < 7:
        raise RuntimeError(f'need all seven matched batch-32 panels; found {len(panels)}')
    canonical = None
    loaded = {}
    for key, (d, _) in panels.items():
        if d['panel_ids'] != expected:
            raise ValueError(f'unmatched panel indices for {key}')
        a = np.load(d['generated_array_path'], allow_pickle=False)
        if canonical is None:
            canonical = {k: a[k].copy() for k in ('panel_ids', 'lengths', 'states', 'geometry')}
        for name, value in canonical.items():
            if not np.array_equal(value, a[name]):
                raise ValueError(f'contact/panel mismatch for {key}: {name}')
        loaded[key] = (d, a)

    ref_ddim = (18, 50, 'ddim', 'raw')
    ref_ddpm = (18, 50, 'ddpm', 'raw')
    if ref_ddim not in loaded or ref_ddpm not in loaded:
        raise RuntimeError('both full 18x50 reference panels are required')
    refs = (ref_ddim, ref_ddpm)
    rows, per_motion = [], []
    rng = np.random.default_rng(3407)
    for candidate, (cd, _) in loaded.items():
        for ref in refs:
            if candidate == ref:
                continue
            rd = loaded[ref][0]
            cp = cd['unweighted_residuals']['per_source']
            rp = rd['unweighted_residuals']['per_source']
            for metric in METRICS:
                x = np.asarray([p.get(metric, np.nan) for p in cp], dtype=float)
                y = np.asarray([p.get(metric, np.nan) for p in rp], dtype=float)
                ok = np.isfinite(x) & np.isfinite(y)
                delta = x[ok] - y[ok]
                ids = np.asarray(cd['panel_ids'])[ok]
                if len(delta) == 0:
                    continue
                sims = rng.choice(delta, size=(5000, len(delta)), replace=True).mean(axis=1)
                a_mean, r_mean = float(x[ok].mean()), float(y[ok].mean())
                rows.append(dict(candidate=f"o{candidate[0]}_i{candidate[1]}_{candidate[2]}",
                                 reference=f"o{ref[0]}_i{ref[1]}_{ref[2]}", metric=metric,
                                 paired_sources=len(delta), candidate_mean=a_mean, reference_mean=r_mean,
                                 difference_candidate_minus_reference=float(delta.mean()),
                                 percent_vs_reference=100*float(delta.mean())/abs(r_mean) if r_mean else None,
                                 ci95_low=float(np.quantile(sims,.025)), ci95_high=float(np.quantile(sims,.975))))
                for source_id, ax, ry, dx in zip(ids, x[ok], y[ok], delta):
                    per_motion.append(dict(source=int(source_id),
                                           caption=cd['captions'][cd['panel_ids'].index(int(source_id))],
                                           candidate=f"o{candidate[0]}_i{candidate[1]}_{candidate[2]}",
                                           reference=f"o{ref[0]}_i{ref[1]}_{ref[2]}",
                                           metric=metric,candidate_value=ax,reference_value=ry,
                                           difference_candidate_minus_reference=dx))
    for path, values in ((RESULTS/'sampler_fidelity.csv', rows),
                         (RESULTS/'sampler_fidelity_per_motion.csv', per_motion)):
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator='\n')
            writer.writeheader(); writer.writerows(values)
    print(f'validated {len(loaded)} matched panels; wrote {len(rows)} summary rows, {len(per_motion)} source rows, and {len(timing_summary)} timing medians')


if __name__ == '__main__':
    main()
