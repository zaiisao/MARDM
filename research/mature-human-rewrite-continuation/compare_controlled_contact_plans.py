"""Source-paired bootstrap contrasts for the 32-motion plan intervention audit."""
import argparse
import json
from pathlib import Path

import numpy as np


def ci(values, seed):
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if not len(x):
        return {'n': 0, 'mean': None, 'ci95': [None, None]}
    boot = x[np.random.default_rng(seed).integers(0, len(x), (20000, len(x)))].mean(1)
    return {'n': int(len(x)), 'mean': float(x.mean()),
            'ci95': [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    data = json.loads(a.input.read_text())
    groups = {}
    for row in data['per_motion']:
        key = (row['arm'], row['weights'], row['panel_index'], row['plan'])
        groups.setdefault(key, []).append(row)
    metrics = ('near_ground_support_speed_m_s', 'near_ground_low_frequency_speed_m_s',
               'near_ground_high_frequency_jitter_rms_m_s', 'root_travel_m',
               'root_relative_joint_speed_m_s', 'airborne_foot_speed_m_s', 'airborne_clearance_m',
               'ground_penetration_mean_m', 'ground_contact_coverage',
               'prescribed_stick_interval_mean_net_displacement_m', 'prescribed_stick_interval_mean_path_length_m',
               'left_stick_support_speed_m_s', 'right_stick_support_speed_m_s',
               'left_slide_support_speed_m_s', 'right_slide_support_speed_m_s')
    means = {}
    for key, rows in groups.items():
        means[key] = {m: float(np.mean([r[m] for r in rows if r.get(m) is not None]))
                      if any(r.get(m) is not None for r in rows) else None for m in metrics}
    paired = {}
    for arm in ('A', 'B'):
        for weights in ('raw', 'ema'):
            paired[f'{arm}_{weights}'] = {}
            ids = sorted({key[2] for key in means if key[:2] == (arm, weights)})
            for plan in ('shift_plus_one_token', 'left_right_swap', 'stick_slide_swap'):
                paired[f'{arm}_{weights}'][plan] = {}
                for j, metric in enumerate(metrics):
                    values = []
                    for idx in ids:
                        base = means[(arm, weights, idx, 'posterior')][metric]
                        edited = means[(arm, weights, idx, plan)][metric]
                        if base is not None and edited is not None:
                            values.append(edited-base)
                    paired[f'{arm}_{weights}'][plan][metric] = ci(values, 71000+j+len(paired[f'{arm}_{weights}'][plan]))
    transfer = {}
    for arm in ('A', 'B'):
        for weights in ('raw', 'ema'):
            cross_minus_same = []
            left_change = []; right_change = []
            for idx in sorted({key[2] for key in means if key[:2] == (arm, weights)}):
                base = means[(arm, weights, idx, 'posterior')]
                swap = means[(arm, weights, idx, 'left_right_swap')]
                if all(base[k] is not None for k in ('left_stick_support_speed_m_s','right_stick_support_speed_m_s')) and all(swap[k] is not None for k in ('left_stick_support_speed_m_s','right_stick_support_speed_m_s')):
                    lo, ro = base['left_stick_support_speed_m_s'], base['right_stick_support_speed_m_s']
                    ls, rs = swap['left_stick_support_speed_m_s'], swap['right_stick_support_speed_m_s']
                    same = abs(ls-lo)+abs(rs-ro)
                    cross = abs(ls-ro)+abs(rs-lo)
                    cross_minus_same.append(cross-same)
                    left_change.append(ls-lo); right_change.append(rs-ro)
            transfer[f'{arm}_{weights}'] = {'cross_minus_same_side_absolute_speed_difference_m_s': ci(cross_minus_same, 72000),
                'left_stick_speed_change_m_s': ci(left_change, 72001),
                'right_stick_speed_change_m_s': ci(right_change, 72002)}
    out = {'source': str(a.input), 'bootstrap_unit': 'motion source; the two fixed generation seeds are averaged within source',
           'paired_plan_minus_posterior': paired, 'left_right_swap_transfer_check': transfer}
    a.out.write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'out': str(a.out), 'conditions': len(paired), 'motion_sources_per_condition': 32}, indent=2))


if __name__ == '__main__':
    main()
