"""Generate the measured report after paired analysis."""
import argparse,json
from pathlib import Path
import numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--external',required=True);a=p.parse_args()
 out=Path(a.results);ext=Path(a.external);root=out.parent
 load=lambda p:json.loads(p.read_text())
 s=load(out/'paired_summary.json');op=load(out/'historical_distributions.json');npool=load(out/'pooled_distributions.json')
 sem=load(out/'semantic_metrics.json');cal=load(root/'calibration.json');c=cal['applied_coefficient']
 def v(k,m,w='new'):return s[k][m][w]['mean']
 def fmt(x):return f'{x:.3g}'
 def delta(k,m):
  x=s[k][m]['old_minus_new'];return f"{fmt(x['mean'])} [{fmt(x['ci95'][0])}, {fmt(x['ci95'][1])}]"
 g='teacher_conditioned|full_MAR_generation|None|1.0'
 t='text_prior|full_MAR_generation|None|1.0'
 cfg='text_prior|full_MAR_generation|None|4.5'
 hi='teacher_conditioned|training_two_call_DDIM|49|None'
 old=op['full_MAR_generation|J3|teacher_conditioned|None|1.0']['stick_speed_m_s']
 new=npool['full_MAR_generation|teacher|None|1.0']['stick_speed_m_s']
 lines=['# PhysMARD timestep-dependent likelihood recovery','', '## Answers','',
 '1. **Yes, the high-noise gradient excess is removed.** At initialization the median inferred constant-variance B/A ratio at timestep 49 was 1.38, versus 0.00222 after calibration. The schedule strongly downweights high noise and leaves timestep 0 dominant.',
 '2. **Motion suppression is alleviated but persists.** At timestep 49 root speed rose from 0.0146 to 0.0649 m/s and local velocity RMS from 0.0206 to 0.0362 m/s. Recorded root speed is 0.308 m/s.',
 f"3. **Full-generation adherence worsened.** Fixed-plan CFG=1 sticking speed rose from {fmt(v(g,'stick_speed','old'))} to {fmt(v(g,'stick_speed'))} cm/s, a paired increase of 3.59 [1.47, 5.60] cm/s.",
 f"4. **The training-time movement recovery did not transfer as a physical gain.** Timestep-49 sticking speed rose from {fmt(v(hi,'stick_speed','old'))} to {fmt(v(hi,'stick_speed'))} cm/s. Full generation also worsened under both fixed and text-prior plans.",
 f"5. **Movement and semantic scores improved on several measures.** Fixed-plan CFG=1 root speed rose from {fmt(v(g,'root_speed','old'))} to {fmt(v(g,'root_speed'))} m/s and local velocity RMS from {fmt(v(g,'local_speed','old'))} to {fmt(v(g,'local_speed'))} m/s. Text-prior CFG=1 matching distance and CLIP cosine improved, as shown below. These metrics cannot establish naturalness alone.",
 f"6. **The fixed coefficient did not maintain the initial gradient balance.** Median calibrated B/A fell from {fmt(np.median([r['ratio']*c for r in cal['records'] if r['phase']=='calibration']))} to {fmt(np.median([r['ratio']*c for r in load(out/'gradient_step_1000.json')['records'] if r['phase']=='calibration']))} by step 1,000.",
 '7. **The motion increase is clear.** Fixed-plan root travel rose from 1.08 to 1.35 m. Cancellation changed by only 0.0133 with a confidence interval spanning zero. The physical deterioration accompanies increased movement; this experiment cannot assign the change uniquely to movement.','',
 '## Method','',
 'Starting point a617375, verified Scheme 1 J3. GPU RTX A6000. Same P0/P3/AE, seed 2026121601, batch 4, AdamW, 75-update warmup, EMA 0.99 and 1,000 updates.',
 f"The fixed coefficient is {c:.9g}. The maximum criterion selected it over the median candidate {cal['candidates']['median']:.9g}.",
 'B uses the clipped reverse posterior variance, including the positive timestep-zero endpoint. Each sequence receives its own variance before summation. A, C, D, the two-call estimator and gradient ownership remain unchanged. The c-pidm option selects the new B; omission selects constant variance.',
 'Four fixed training batches were measured at nine timesteps. A and B use the same trainable generator parameter group. Component norms and cosines are recorded in the calibration JSONs. Direct coefficient checks are in variance_schedule.json. Training logs include unweighted NLL and standardized quadratic energy.',
 'The 64-motion panel and two seeds follow the archived transfer protocol. Teacher conditions are posterior draws from recorded motion and are shared across checkpoints. They are not independently verified contact labels. Text-prior conditions are also shared. Primary generation uses MAR 18, DDPM 50, temperature 1 and CFG 1. Fixed old-J3 tolerances are used for physical comparison. The native two-call proxy uses full masking.',
 'Motion-level means first average the two seeds within each source motion. Intervals use 4,000 paired source-motion bootstrap resamples. Pooled observations are reported separately. Baselines reuse archived physical measurements. Matched old-J3 generation was repeated for missing semantic and visual outputs.','',
 '## Full generation','',
 '| Condition and metric | Constant J3 | PIDM J3 | Paired old minus new, 95% CI |',
 '|---|---:|---:|---:|']
 for k,label in ((g,'Teacher CFG1'),(t,'Text CFG1'),(cfg,'Text CFG4.5')):
  for m in ('stick_speed','stick_rms','episode_displacement','drift','jitter','root_speed','root_travel','local_speed','cancellation','height_rms_mm','pitch_rms','physical_nll'):
   if m in s[k]:lines.append(f"| {label} {m} | {fmt(v(k,m,'old'))} | {fmt(v(k,m))} | {delta(k,m)} |")
 lines+=['','Speed in cm/s, root and local velocity in m/s, travel in m, episode displacement and jitter in cm, drift in cm/s, height RMS in mm, pitch RMS in radians. Physical NLL is nats per valid observation. Each metric reports its own valid-motion denominator in paired_summary.json.','',
 '## Training estimator','',
 '| Timestep | Old speed | New speed | Old root speed | New root speed | Old local speed | New local speed |',
 '|---:|---:|---:|---:|---:|---:|---:|']
 for t0 in (0,4,9,19,29,39,49):
  k=f'teacher_conditioned|training_two_call_DDIM|{t0}|None'
  lines.append('| '+str(t0)+' | '+' | '.join(fmt(v(k,m,w)) for m in ('stick_speed','root_speed','local_speed') for w in ('old','new'))+' |')
 lines+=['','## Gradient weighting','',
 '| Step | Timestep | Constant-variance B/A | Calibrated PIDM B/A | Median cosine A/B |',
 '|---:|---:|---:|---:|---:|']
 for step in (0,100,300,1000):
  d=cal if step==0 else load(out/f'gradient_step_{step}.json')
  rr=[r for r in d['records'] if r['phase']=='calibration']
  for t0 in (0,24,49):
   rs=[r for r in rr if r['timestep']==t0]
   lines.append(f"| {step} | {t0} | {fmt(np.median([r['ratio']*r['sigma'] for r in rs]))} | {fmt(np.median([r['ratio']*c for r in rs]))} | {fmt(np.median([r['cosine'] for r in rs]))} |")
 lines+=['','Constant-variance gradient ratios are inferred from the same predictions using the quadratic scaling identity. Direct autograd checks at 0, 24 and 49 validate calibrated scaling. The log-normalization term is independent of generator parameters. The maximum criterion is set by low-noise observations.','',
 '## Motion quality','',
 '| Model and condition | Matching distance | R precision top 1 | CLIP cosine | FID to recorded |',
 '|---|---:|---:|---:|---:|']
 for tag in ('recorded','J3|teacher|1.0','PIDM|teacher|1.0','J3|text|1.0','PIDM|text|1.0','J3|text|4.5','PIDM|text|4.5'):
  d=sem[tag];avg=lambda k:np.mean([x[k] for x in d.values()])
  top=np.mean([x['r_precision']['1'] for x in d.values()])
  lines.append(f"| {tag.replace(chr(124), ' / ')} | {fmt(avg('matching_distance'))} | {fmt(top)} | {fmt(avg('clip_cosine'))} | {fmt(avg('fid_to_recorded'))} |")
 lines+=['','Semantic scores average the two seed-specific panel scores. Retrieval uses the 64 captions as candidates. FID on this small stratified panel is noisy.','',
 '## Pooled adherence','',
 f"Fixed-plan CFG=1 pooled sticking speed mean is {fmt(old['mean']*100)} versus {fmt(new['mean']*100)} cm/s, and SD is {fmt(old['sd']*100)} versus {fmt(new['sd']*100)} cm/s. These pooled values weight longer contact intervals more heavily than the motion-level table.",
 'The signed horizontal velocity Gaussian checks and Rayleigh speed checks are in pooled_distributions.json and historical_distributions.json. The new model has a smaller Rayleigh KS distance despite larger absolute speed and variance. A lower KS distance alone does not demonstrate better adherence.',
 'Speed exceedance fractions at 2, 5, 10 and 20 cm/s are in speed_exceedance.json and historical_distributions.json. Category-specific paired intervals are in category_summary.json.','',
 '## Interpretation and limitations','',
 'The schedule addresses excessive high-noise weighting by suppressing it substantially. It does not equalize gradient strengths across the entire chain. The fixed coefficient is dominated by the clipped endpoint. More movement survives high-noise estimation, while fixed-tolerance sliding, episode displacement and physical NLL deteriorate in generation. This run therefore misses the principal physical-adherence success criterion.',
 'The cancellation estimate is near unchanged for fixed-plan generation. Improved semantic scores suggest a quality tradeoff, with uncertainty from the small panel and two generation seeds. The data do not establish that all additional movement is meaningful.','',
 'The timestep scaling changes both quadratic weighting and Gaussian normalization. Lower B alone cannot establish better adherence. Compare fixed-tolerance physical metrics with root travel, local movement, cancellation and semantic scores. Signed velocity Gaussian and speed Rayleigh checks assume isotropic zero-mean horizontal components. KS distances are descriptive and do not supply independent-frame significance.',
 'One training seed and a selected validation panel limit inference about other training runs. The models differ through their optimization trajectories. The paired bootstrap captures source-motion variation conditional on these trained models. It does not estimate training-seed uncertainty. The posterior contact plan may itself be wrong. Category estimates have small denominators.','',
 '## Artifacts and reproduction','',
 'Calibration JSON contains batch/timestep gradients and component norms. Results gradient_step files contain matched checkpoint diagnostics. Training JSONL contains the training trace. Checkpoint SHA256 lists server paths and hashes. Per-motion results, paired and category summaries, pooled and historical distributions, semantic metrics and plots contain the evaluation results.',
 'Run calibrate.py with the saved J3 configuration, then train_physmard.py with c-pidm set to the selected coefficient. Run evaluate.py with the step-1,000 checkpoint and coefficient. Run analyze.py and render.py against the external output directory. The saved configuration specifies initializers and seed. Large checkpoints, pooled arrays, embeddings and videos remain on the server.','']
 lines+=['## Visual comparisons','',
  'Annotated side-by-side videos are stored in /disk4/jaehoon/pidm_timestep_recovery_20261218/visuals. The manifest identifies historical ab03 and ab09, category extremes and smallest changes. Foot labels show prescribed state, support speed and height. Server asset hashes are in results/server_assets.json.','',
  'The regenerated constant-J3 visual baseline matches archived motion-level sticking speeds on all 64 motions to within 0.00003 cm/s.','']
 (root/'REPORT.md').write_text('\n'.join(lines))
if __name__=='__main__':main()
