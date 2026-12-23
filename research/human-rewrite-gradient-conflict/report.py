"""Write an evidence based report for every completed matched milestone."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
ARMS=['control','c_0.0001','c_0.001','c_0.01']
STEPS=[100,500,1000,5000]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--results',type=Path,required=True);a=p.parse_args()
    agg=json.loads((a.results/'aggregates.json').read_text())
    matching=json.loads((a.results/'matching.json').read_text())
    steps=matching['completed_milestones'];g=agg['gradients'];m=agg['generation']
    manifest=[]
    for s in steps:
        for arm in ARMS:
            f=a.root/arm/f'step_{s:04d}.pt'
            if f.exists():manifest.append(dict(arm=arm,step=s,path=str(f),bytes=f.stat().st_size,sha256=sha(f)))
    (a.results/'checkpoint_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=['# Matched reconstruction and physics experiment','',
      'Base: `human-rewrite` at `1a120eb1689bb58ca184cfc91d2141b981e8abc3`. '
      'Four generators trained from identical random initialization on HumanML3D. '
      'Native direct z0 DDPM, reconstruction VLB, PIDM variance, frozen AE and contact models. '
      'AdamW, batch 64, learning rate 2e-4, betas 0.9 and 0.99, weight decay 1e-5, '
      '2,000-update warmup and EMA 0.9999. Evaluation uses raw weights, CFG 1, '
      '18 MAR iterations and 50 DDPM steps. Four fixed validation batches of eight '
      'use mixed native timesteps in evaluation mode. Gradient norms cover all trainable '
      'generator parameters. The control measures the hypothetical c=0.0001 physics gradient; '
      'its training gradient excludes physics.','',
      f"Initialization and data, index and timestep hashes agree for {matching['matched_updates']} shared updates. "
      'Generated geometry and contact paths match across arms. Generation uses eight fixed prompts and one seed; '
      'paired bootstrap intervals over prompts are exploratory and do not capture training seed variation.','',
      '## Gradient and generation results','',
      '| Update | Arm | Mean cosine | Negative batches / 4 | Physics / recon norm | Stick cm/s | Penetration cm | Root travel m | Joint speed m/s | Swing m/s |',
      '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in steps:
      for arm in ARMS:
        if arm not in g[str(s)]:continue
        x=g[str(s)][arm];y=m[str(s)][arm]
        def fmt(v):return 'n/a' if v is None else f'{v:.3f}'
        lines.append(f"| {s} | {arm} | {x['cosine']:.3f} | {x['negative_batches']} | {x['ratio']:.3f} | "+
          ' | '.join(fmt(y[k]) for k in ['sticking_cm_s','penetration_cm','root_travel_m','joint_speed_m_s','swing_speed_m_s'])+' |')
    lines+=['','## Interpretation','']
    for s in steps:
        c=g[str(s)]['control'];base=m[str(s)]['control']
        parts=[]
        for arm in ARMS[1:]:
            if arm not in g[str(s)]:continue
            v=g[str(s)][arm];y=m[str(s)][arm]
            def delta(k):
                return 'n/a' if y[k] is None or base[k] is None else f'{y[k]-base[k]:+.3f}'
            parts.append(f"{arm}: cosine {v['cosine']:+.3f} ({v['negative_batches']}/4 negative), "
                f"sticking {delta('sticking_cm_s')} cm/s, root travel {delta('root_travel_m')} m, "
                f"joint speed {delta('joint_speed_m_s')} m/s versus control")
        lines.append(f"- Update {s}: "+'; '.join(parts)+'.')
    last=steps[-1]
    base=m[str(last)]['control']
    lines+=['',f'### Movement tradeoff at update {last}','']
    for arm in ARMS[1:]:
        if arm not in m[str(last)]:continue
        v=m[str(last)][arm];gg=g[str(last)][arm]
        def pct(k):
            return 100*(v[k]/base[k]-1) if v[k] is not None and base[k] else float('nan')
        lines.append(f"- {arm}: sticking {pct('sticking_cm_s'):+.1f}%, "
            f"root travel {pct('root_travel_m'):+.1f}%, joint speed {pct('joint_speed_m_s'):+.1f}%, "
            f"swing {pct('swing_speed_m_s'):+.1f}%, penetration {pct('penetration_cm'):+.1f}% "
            f"versus control. Mean cosine {gg['cosine']:+.3f}.")
    if len(steps)>1:
        lines+=['','### Conflict and suppression','']
        for arm in ARMS[1:]:
            present=[s for s in steps if arm in g[str(s)]]
            if len(present)<2:continue
            cs=[g[str(s)][arm]['cosine'] for s in present]
            rs=[m[str(s)][arm]['root_travel_m']/m[str(s)]['control']['root_travel_m'] for s in present]
            corr=float(np.corrcoef(cs,rs)[0,1]) if np.std(cs)>0 and np.std(rs)>0 else None
            lines.append(f"- {arm}: mean cosine from {cs[0]:+.3f} to {cs[-1]:+.3f}; "
                f"root travel ratio from {rs[0]:.3f} to {rs[-1]:.3f}. "
                + (f"Across these {len(present)} checkpoints, descriptive Pearson r = {corr:+.3f}."
                   if corr is not None else 'Correlation undefined.'))
        lines.append('These checkpoints are dependent and few in number. Coefficient, gradient magnitude, '
                     'and training progress change together, so the correlations cannot identify a causal effect.')
    lines+=['','A negative cosine measures local gradient opposition on these batches. '
      'The coefficient also changes the physical variance and its gradient scale. '
      'Comparisons across four arms and checkpoints from one initialization cannot establish '
      'that gradient conflict causes suppression. Use the paired intervals and motion quality '
      'proxies in the CSV files to assess movement alongside sliding. Jerk and bone-length '
      'variation are limited proxies for motion quality. Airborne clearance is measured on '
      'the prescribed airborne transitions, with missing values when none exist.','',
      '## Artifacts','',
      'Gradient components, per-prompt metrics and paired bootstrap intervals are in the CSV files. '
      'The checkpoint manifest records server paths and hashes. Matched skeleton animations use '
      'the same camera across arms. Full training logs, raw and EMA weights, optimizer states and '
      'generated arrays are stored under '+str(a.root)+'.',
      '', 'Reproduce with the MARDM environment and the commands in the experiment README.']
    if matching.get('failures'):
        lines+=['','## Missing milestones','']
        for arm,fail in matching['failures'].items():
            lines.append(f"- {arm}: stopped after update {fail['last_completed_update']}; "
                         f"update {fail['failed_update']} failed with {fail['error']}. "
                         "Later milestones are unavailable.")
    lines+=['','### Interpretation of gradient conflict','']
    for arm in ARMS:
        observed=[(s,g[str(s)][arm]) for s in steps if arm in g[str(s)]]
        neg=sum(v['negative_batches'] for _,v in observed)
        means=', '.join(f"{s}: {v['cosine']:+.3f}" for s,v in observed)
        lines.append(f"- {arm}: {neg}/{4*len(observed)} audit batches had negative cosine. "
                     f"Checkpoint mean cosines were {means}.")
    lines+=['The measured suppression at the larger coefficients must be read alongside '
            'these local gradients. A positive mean cosine can coexist with lower generated '
            'movement. This experiment changes the physical scale and its gradient together, '
            'so it cannot isolate gradient conflict as the cause. Four validation batches '
            'and one training seed limit the inference.']
    for arm in ARMS:
        failure=next(iter((a.root/arm).glob('training_failed_*.jsonl')),None)
        if failure is not None:
            import gzip
            old=[json.loads(x) for x in failure.read_text().splitlines()]
            new=[json.loads(x) for x in (a.root/arm/'training.jsonl').read_text().splitlines()]
            overlap=min(len(old),len(new))
            matched=all(old[i]['data_sha256']==new[i]['data_sha256'] and
                        old[i]['timestep_sha256']==new[i]['timestep_sha256'] for i in range(overlap))
            with gzip.open(a.results/f'original_attempt_{arm}.jsonl.gz','wt') as f:
                f.write(failure.read_text())
            lines+=['','## Interrupted attempt','',
                f'{arm} stopped after {len(old)} updates when decoded ankle/toe coordinates became nonfinite. '
                f'The run resumed from its latest checkpoint with optimizer and EMA state. '
                f'Data and timestep hashes agree for {overlap} overlapping updates: {matched}. '
                'The original attempt log is preserved. CUDA arithmetic may differ after replay.']
    (a.results/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
