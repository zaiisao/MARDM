"""Paired source-bootstrap comparison of raw and EMA contact-panel audits."""
import argparse
import json
from pathlib import Path

import numpy as np


def paired(a, b, seed):
    pairs = [(x, y) for x, y in zip(a, b)
             if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)]
    if not pairs:
        return {'n': 0, 'raw_minus_ema': None, 'ci95': [None, None]}
    delta = np.asarray([x-y for x, y in pairs], dtype=np.float64)
    boot = delta[np.random.default_rng(seed).integers(0, len(delta), (20000, len(delta)))].mean(1)
    return {'n': int(len(delta)), 'raw_minus_ema': float(delta.mean()),
            'ci95': [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}


def contrast(a, b, keys, seed):
    return {key: paired([x.get(key) for x in a], [x.get(key) for x in b], seed+i)
            for i, key in enumerate(keys)}


def paired_interaction(raw_left, raw_right, ema_left, ema_right, key, seed):
    deltas = []
    for rl, rr, el, er in zip(raw_left, raw_right, ema_left, ema_right):
        values = (rl.get(key), rr.get(key), el.get(key), er.get(key))
        if all(x is not None and np.isfinite(x) for x in values):
            deltas.append((values[0]-values[1]) - (values[2]-values[3]))
    if not deltas:
        return {'n': 0, 'raw_minus_ema_contrast': None, 'ci95': [None, None]}
    d = np.asarray(deltas, dtype=np.float64)
    boot = d[np.random.default_rng(seed).integers(0, len(d), (20000, len(d)))].mean(1)
    return {'n': int(len(d)), 'raw_minus_ema_contrast': float(d.mean()),
            'ci95': [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--ema', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    raw, ema = json.loads(a.raw.read_text()), json.loads(a.ema.read_text())
    if raw['step'] != ema['step'] or raw['weights'] != 'raw' or not ema['weights'].lower().startswith('ema'):
        raise ValueError('expected matched step-2000 raw and EMA audits')
    output = {'step': raw['step'], 'comparison': 'raw minus EMA; paired by identical motion source',
              'raw_audit': str(a.raw), 'ema_audit': str(a.ema), 'quality_point_difference_raw_minus_ema': {},
              'paired_raw_minus_ema': {'plan_independent': {}, 'plan_conditioned': {}},
              'four_way_contrasts': {'raw': raw['paired_contrasts'], 'ema': ema['paired_contrasts'],
                                     'raw_minus_ema_contrast_interaction': {}}}
    for cond in ('A1', 'A2', 'B1', 'B2'):
        output['quality_point_difference_raw_minus_ema'][cond] = {
            key: raw['quality'][cond][key] - ema['quality'][cond][key]
            for key in raw['quality'][cond]}
    for tol, raw_conditions in raw['per_motion']['plan_independent'].items():
        output['paired_raw_minus_ema']['plan_independent'][tol] = {}
        for cond, rr in raw_conditions.items():
            er = ema['per_motion']['plan_independent'][tol][cond]
            keys = [k for k in rr[0] if k in er[0]]
            output['paired_raw_minus_ema']['plan_independent'][tol][cond] = contrast(rr, er, keys, 88000+len(output['paired_raw_minus_ema']['plan_independent'][tol]))
        output['paired_raw_minus_ema']['plan_conditioned'][tol] = {}
        for cond_plan, rr in raw['per_motion']['plan_conditioned'][tol].items():
            er = ema['per_motion']['plan_conditioned'][tol][cond_plan]
            keys = [k for k in rr[0] if k in er[0]]
            output['paired_raw_minus_ema']['plan_conditioned'][tol][cond_plan] = contrast(rr, er, keys, 89000+len(output['paired_raw_minus_ema']['plan_conditioned'][tol]))
    raw_conditions = raw['per_motion']['plan_independent']['height_tol_2sd']
    ema_conditions = ema['per_motion']['plan_independent']['height_tol_2sd']
    metrics = [k for k in raw_conditions['A1'][0] if k in ema_conditions['A1'][0]]
    for label, left, right in (('B1_minus_A1', 'B1', 'A1'), ('B2_minus_A2', 'B2', 'A2'),
                               ('A2_minus_A1', 'A2', 'A1'), ('B2_minus_B1', 'B2', 'B1')):
        out_key = f'height_tol_2sd/plan_independent/{label}'
        output['four_way_contrasts']['raw_minus_ema_contrast_interaction'][out_key] = {
            metric: paired_interaction(raw_conditions[left], raw_conditions[right],
                                       ema_conditions[left], ema_conditions[right], metric, 90000+i)
            for i, metric in enumerate(metrics)}
    a.out.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'out': str(a.out), 'conditions': 4, 'paired_tolerances': list(output['paired_raw_minus_ema']['plan_independent'])}, indent=2))


if __name__ == '__main__':
    main()
