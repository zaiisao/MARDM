"""Build the final report from completed, immutable evaluation artifacts."""
import json
from pathlib import Path
import numpy as np
R=Path(__file__).parent/'results'
def main():
 s=json.loads((R/'summary_final.json').read_text())
 means={(r['panel'],r['arm'],r['metric']):r for r in s['means'] if r['step']==10000}
 pairs={(r['panel'],r['contrast'],r['metric']):r for r in s['paired'] if r['step']==10000}
 lines=['# Matched motion67 autoencoder comparison','',
 '## Result','',
 'Motion67 improves planted-foot drift and jitter relative to CAWD, but retains a root-velocity and skeletal reconstruction penalty. The handoff’s condition for advancing is not met: the root and bone penalties remain material. Do not advance to diffusion on this evidence. No diffusion integration was run.','',
 '## Protocol','',
 'Three fresh 67D AEs, identical initial weights and crop-stream hashes, seed 3407, batch 256, 64-frame crops, 10,000 AdamW updates. Learning rate 2e-4 with 2,000-step warmup, betas (0.9, 0.99), zero weight decay. Loss: smooth L1 on all channels plus smooth L1 on channels 4:67. Native statistics were fitted on train.txt only with native feature-group scaling; CAWD and motion67 statistics use fixed training crops. The original native normalization run is preserved as a supplementary reference. All arms use valid raw crops before transformation.','',
 'Primary panel: 128 historical clips; secondary: 49 handoff-selected clips. Source IDs are grouped after removing the mirror prefix; training overlaps are excluded. Planted windows are fixed from recordings (11 frames, 3 cm height, 2 cm horizontal radius). Metrics are averaged within source. Paired 95% intervals use 2,000 source bootstrap resamples and one training seed.','',
 '## Final world-space metrics','',
 '| Panel / metric | Native | CAWD | Motion67 | Sources |',
 '|---|---:|---:|---:|---:|']
 metrics=[('drift_err','Planted endpoint error (cm)'),('jitter_err','Planted jitter error (mm)'),('drift','Raw planted endpoint displacement (cm)'),('jitter','Raw planted jitter (mm)'),('rootvel','Root velocity RMSE (cm/s)'),('footvel','Foot velocity RMSE (cm/s)'),('bone','Bone-length RMSE (cm)'),('shin','Shin-length RMSE (cm)'),('footbone','Foot-length RMSE (cm)'),('root_travel_m','Root travel (m)'),('swing_speed_m_s','Swing speed (m/s)'),('body_speed_m_s','Body speed (m/s)'),('upper_speed_m_s','Upper-body speed (m/s)'),('phase0','Foot velocity phase 0 (cm/s)'),('phase1','Foot velocity phase 1 (cm/s)'),('phase2','Foot velocity phase 2 (cm/s)'),('phase3','Foot velocity phase 3 (cm/s)')]
 for pn in ['primary','secondary']:
  for k,label in metrics:
   rr=[means.get((pn,arm,k),{}) for arm in ['native','cawd','motion67']]
   vals=[f"{r['mean']:.3f}" if r.get('mean') is not None else '—' for r in rr]
   lines.append(f"| {pn}: {label} | {' | '.join(vals)} | {min(r.get('n_sources',0) for r in rr)} |")
 lines+=['','## Paired motion67 minus CAWD','',
 '| Panel / metric | Difference [95% CI] | Sources |','|---|---:|---:|']
 for pn in ['primary','secondary']:
  for k,label in metrics:
   r=pairs.get((pn,'motion67 - cawd',k))
   if r:lines.append(f"| {pn}: {label} | {r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {r['n_sources']} |")
 lines+=['','## Frozen decoder interventions','',
 'Each arm starts at its own encoded reference latent and decoded baseline. Separate steepest-descent latent searches target a 10% RMS reduction in horizontal planted-edge speed or window endpoint displacement. All tokens and matched 50%/25% adjustable-token masks are tested. The first four primary clips are used; masks are fixed across arms. These are local decoder probes, not generator training or evidence of diffusion transfer.','',
 '| Arm / target / tokens | Reached / attempted | Common successes | Root travel Δ (m) | Body speed Δ (m/s) | Swing speed Δ (m/s) | Bone RMSE Δ (cm) |',
 '|---|---:|---:|---:|---:|---:|---:|']
 files=[R/'decoder_native_v2.json',R/'decoder_cawd_v2.json',R/'decoder_motion67_v2.json']
 data=[json.loads(f.read_text()) for f in files]
 for arm,rows in zip(['native','cawd','motion67'],data):
  for kind in ['speed','endpoint']:
   for mask in [1.,.5,.25]:
    selected=[r for r in rows if r['kind']==kind and r['mask']==mask]
    common=set(r['motion_id'] for r in selected if r['status']=='reached')
    for other in data:common &= set(r['motion_id'] for r in other if r['kind']==kind and r['mask']==mask and r['status']=='reached')
    good=[r for r in selected if r['motion_id'] in common]
    ds=[]
    for key in ['root_travel_m','body_speed_m_s','swing_speed_m_s','bone']:
     vs=[r[key+'_after']-r[key+'_before'] for r in good if key+'_before' in r and np.isfinite(r[key+'_after']-r[key+'_before'])]
     ds.append(f'{np.mean(vs):+.4f}' if vs else '—')
    lines.append(f"| {arm} / {kind} / {mask:g} | {sum(r['status']=='reached' for r in selected)} / {len(selected)} | {len(good)} | {' | '.join(ds)} |")
 for arm,rows in zip(['native','cawd','motion67'],data):
  errs=[abs(r['analytic']-r['finite_difference'])/max(abs(r['analytic']),1e-20) for r in rows if 'analytic' in r]
  lines+=['',f"{arm}: max finite-difference relative error {max(errs):.2g}; near-zero {sum(r['status']=='near_zero' for r in rows)}, unattained {sum(r['status']=='unattained' for r in rows)}."]
 lines+=['','## Interpretation and limits','',
 'On the primary panel, motion67 reduces endpoint error by 36.8% and jitter error by 37.0% versus CAWD, while root velocity RMSE rises 67.7% and bone RMSE rises 26.5%. Root travel differs by only 0.003 m on average; similar movement magnitude does not imply identical motion. The secondary panel shows the same direction of tradeoff. The paired errors reveal remaining fidelity costs. Review worst_final.json for source regressions, and the per-motion CSVs for failures and token phases. The decoder probe covers four clips and local latent directions only. The training seed is not replicated; bootstrap intervals describe source variation, not training variability. Planted windows are geometric proxies, not independent contact annotations. The result does not establish that a trained diffusion model can exploit the representation.','',
 '## Reproduction and artifacts','',
 'Earlier decoder outputs with fp64 or step02000 in their names contain incorrect motion IDs due to a line-search variable collision. They are superseded for pairing by the *_v2.json files; the original outputs are preserved. See README.md for commands and normalization details. Checkpoint paths, hashes, configurations and training logs are in results/provenance/manifest.json. The checkpoint archive and train-only native control live under /disk2/janine/sogang_motion67_ae_20261224. The original native reference remains archived. Source-level scores, paired intervals, decoder probes and comparison.png are in results/. The stopped PIDM sweep is documented separately on research/human-rewrite-gradient-conflict.','']
 with (R.parent/'REPORT.md').open('x') as f:f.write('\n'.join(lines))
if __name__=='__main__':main()
