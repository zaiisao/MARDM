"""Build compact, reproducible tables and plot from the saved counterfactual CSVs."""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
OUT = RESULTS / 'cpidm_counterfactual'
OUT.mkdir(parents=True, exist_ok=True)


def read(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def boot(x, seed=3407):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    sims = rng.choice(x, (5000, len(x)), replace=True).mean(1)
    return float(x.mean()), *map(float, np.quantile(sims, [.025, .975]))


# Compare each one-step candidate with the reconstruction-only optimizer update
# under the same checkpoint, batch and random generation panel.
motion_rows = []
for p in sorted(OUT.glob('u*/paired_motion_per_prompt.csv')):
    group = p.parent.name
    # u0000 is the original replicate-0 output duplicated under u0000_rep0.
    if group == 'u0000':
        continue
    src = read(p)
    for alpha in sorted({r['multiplier'] for r in src}, key=float):
        for metric in sorted({r['metric'] for r in src}):
            vals = [float(r['delta']) for r in src if r['multiplier'] == alpha
                    and r['reference'] == '0.0' and r['metric'] == metric]
            if not vals:
                continue
            mean, lo, hi = boot(vals)
            motion_rows.append(dict(replicate=group, checkpoint=int(group.split('_')[0][1:]),
                                    multiplier=float(alpha), metric=metric, prompts=len(vals),
                                    mean_delta=mean, ci95_low=lo, ci95_high=hi))
write(OUT / 'candidate_vs_reconstruction_update.csv', motion_rows)

# Per-foot matched 256-motion fixed-panel contrasts, using the existing evaluator.
foot_rows = []
for p in sorted((RESULTS / 'arm_c_quality100').glob('*/summary.csv')):
    contrast = p.parent.name
    for r in read(p):
        if r['sd'] != '1' or r['observed'] != 'any' or r['foot'] != 'both':
            continue
        if r['plan'] not in ('STICK', 'SLIDE', 'AIR'):
            continue
        if r['metric'] not in ('horizontal_m_s', 'speed_m_s', 'abs_vertical_m_s',
                               'support_horizontal_m_s', 'interval_net_horizontal_m',
                               'edge_fraction'):
            continue
        foot_rows.append(dict(contrast=contrast, plan=r['plan'], metric=r['metric'],
                              paired_sources=r['paired_sources'], paired_A=r.get('paired_A', ''),
                              paired_B=r.get('paired_B', ''), change=r.get('change', ''),
                              percent_change=r.get('percent_change', ''),
                              ci95_low=r.get('CI_low', ''), ci95_high=r.get('CI_high', ''),
                              common_edge_fraction=r.get('common_edge_fraction', '')))
write(RESULTS / 'arm_c_quality100' / 'per_foot_compact.csv', foot_rows)

# Raw / EMA generation-quality metrics copied from the complete 256-motion panels.
quality_rows = []
base = Path('/disk2/janine/mardm_diffgen_physics_100/full_quality')
for arm in ('A_raw', 'B_raw', 'C_raw', 'A_ema', 'B_ema', 'C_ema'):
    path = base / (f'{arm}_quality100.json' if arm == 'A_raw' else f'{arm}/quality100.json')
    obj = json.loads(path.read_text())
    quality_rows.append(dict(arm=arm, **obj['values']))
write(RESULTS / 'arm_c_quality100' / 'quality_metrics.csv', quality_rows)

# Plot the core trade-off at initialization; replicates are shown separately so
# different training batches are not hidden by a pooled estimate.
focus = {'sticking_cm_s': 'Sticking speed (cm/s)',
         'root_travel_m': 'Root travel (m)',
         'airborne_ankle_toe_speed_m_s': 'Airborne ankle/toe speed (m/s)',
         'root_relative_joint_speed_m_s': 'Root-relative joint speed (m/s)'}
coefficient_grid = [0, .001, .003, .01, .03, .1, .3, 1.]
x_position = {v: i for i, v in enumerate(coefficient_grid)}
rows0 = [r for r in motion_rows if r['checkpoint'] == 0 and r['metric'] in focus]
fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
for ax, (metric, title) in zip(axes.flat, focus.items()):
    rs = [r for r in rows0 if r['metric'] == metric]
    for rep in sorted({r['replicate'] for r in rs}):
        rr = sorted((r for r in rs if r['replicate'] == rep), key=lambda x: x['multiplier'])
        ax.plot([x_position[r['multiplier']] for r in rr], [r['mean_delta'] for r in rr], 'o-',
                alpha=.7, linewidth=1, markersize=4, label=rep.replace('u0000_', ''))
    ax.axhline(0, color='black', linewidth=.7)
    ax.set_title(title)
    ax.set_xlabel(r'$c_{PIDM}/c_0$')
    ax.set_ylabel('Change vs reconstruction-only step')
    ax.set_xticks(range(len(coefficient_grid)))
    ax.set_xticklabels(['0', '.001', '.003', '.01', '.03', '.1', '.3', '1'])
    ax.grid(alpha=.25)
axes[0, 0].legend(title='batch replicate', fontsize=8)
fig.suptitle('One-step motion trade-off at common initialization')
fig.savefig(OUT / 'one_step_motion_tradeoff.png', dpi=180)

print(f'Wrote {len(motion_rows)} motion rows, {len(foot_rows)} foot rows and {len(quality_rows)} quality rows')
