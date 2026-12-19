"""Render the evidence-backed report, scoped gates, issue notes and artifact manifests."""
import json,os,gzip,csv,math,datetime
from pathlib import Path
from common import *
from cv_stats import ci
R=HERE/'results'
def read(p):return json.loads(Path(p).read_text())
def fmt(v,d=3):
 if v is None:return '—'
 if isinstance(v,dict):
  if v.get('mean') is None:return '—'
  lo,hi=v['ci95'];return f"{v['mean']:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
 return f'{v:.{d}f}'
def main():
 c=read(R/'components_summary_64.json');t=read(R/'teacher_summary.json')
 m=read(R/'motion_summary.json');e=read(R/'paired_effects.json');p=read(R/'physical_distributions.json')
 conf=read(R/'confirmation_new40.json');cp=read(R/'contact_prior_summary.json');gc=read(R/'geometry_controls.json');fx=read(R/'fixtures_refined.json')
 sig=read(R/'conditioning_trace_summary.json');est=read(R/'training_estimator_summary.json')
 def mov(key,metric):return m.get(key,{}).get(metric,{})
 def diff(a,b,metric):
  return e.get(a+' minus '+b,{}).get(metric,{})
 p0='gen_24_P0_correct_cfg1';j3='gen_24_J3_correct_cfg1'
 p45='gen_24_P0_correct_cfg4.5';j45='gen_24_J3_correct_cfg4.5'
 gates={
 'G1':dict(verdict='PARTIAL',evidence='Posterior anatomy is mostly within simple bounds; no independent real-foot geometry labels. Synthetic known-support recovery is a separate identifiable contract.'),
 'G2':dict(verdict='FAIL',evidence=f"Prior 95% ellipsoid contains {100*c['coverage95']['mean']:.1f}% of posterior draws; raw KL {fmt(c['raw_kl'])} nats/foot. This screens prior agreement with inferred geometry."),
 'G3':dict(verdict='PARTIAL',evidence='Refined planted and airborne fixtures recover intended states; sliding and roll are ambiguous. Independent seven-state annotations are unavailable; binary cross-domain loading is screened separately below.'),
 'G4':dict(verdict='PARTIAL',evidence=f"Correct text improves posterior-path score by {fmt(c['text_prior_advantage'])} nats/frame. Scores use model-derived paths."),
 'G5':dict(verdict='PARTIAL',evidence=f"At t=49 full mask, shifted-minus-correct MSE P0 {fmt(t['P0_t49_mask1.0_shifted']['minus_correct'],5)}, J3 {fmt(t['J3_t49_mask1.0_shifted']['minus_correct'],5)}."),
 'G6':dict(verdict='FAIL',evidence=f"Fixed-plan P0/J3 CFG1 sticking speeds {fmt(mov(p0,'stick_cm_s'))} / {fmt(mov(j3,'stick_cm_s'))} cm/s. Timing uses a geometric proxy and heuristic geometry. Event errors exceed the provisional 0.1 s screen; independent contact truth is unavailable."),
 'G7':dict(verdict='PARTIAL',evidence='Individual residual screens follow below. The virtual likelihood does not require equality of generated marginal distributions.'),
 'G8':dict(verdict='FAIL',evidence=f"CFG1 root travel P0/J3 {fmt(mov(p0,'root_travel_m'))} / {fmt(mov(j3,'root_travel_m'))} m. J3 fails the 10% movement-preservation screen versus P0 at CFG1. Semantic cosine is a proxy; independent quality judgments are unavailable.")}
 dump(HERE/'gate_status.json',gates)
 L=['# PhysMARD component validation and failure attribution','',
 '## Direct answers','',
 f"- Geometry prior agreement with inferred geometry is weak. The nominal 95% prior ellipsoid contains {100*c['coverage95']['mean']:.1f}% of posterior draws on 64 sources. Anatomical truth is unavailable.",
 f"- Contact prior text discrimination is measurable at {fmt(c['text_prior_advantage'])} nats/frame. Synthetic planted and airborne states are recovered, while sliding and roll remain ambiguous.",
 f"- P0 and J3 respond to correct contact timing under teacher forcing. At t=49, shifted-plan MSE penalties are {fmt(t['P0_t49_mask1.0_shifted']['minus_correct'],5)} and {fmt(t['J3_t49_mask1.0_shifted']['minus_correct'],5)}.",
 f"- With native generation at CFG1, P0/J3 prescribed sticking speeds are {fmt(mov(p0,'stick_cm_s'))} / {fmt(mov(j3,'stick_cm_s'))} cm/s. J3 minus P0 is {fmt(diff(j3,p0,'stick_cm_s'))} cm/s. Root travel changes by {fmt(diff(j3,p0,'root_travel_m'))} m, limiting interpretation as improved coordination.",
 f"- CFG4.5 minus CFG1 sticking speed is {fmt(diff(p45,p0,'stick_cm_s'))} cm/s for P0 and {fmt(diff(j45,j3,'stick_cm_s'))} cm/s for J3.",
 '- The first divergence depends on the residual. The matched trace and probability screens below show observed discrepancies. They do not identify an additive causal failure budget.',
 '- Next, independently annotate contact timing and foot geometry on a small source panel, then test feasible plans against the same frozen generator. This separates upstream label error from execution error without training.','',
 '## Scope and methods','',
 'The base commit and checkpoint SHA-256 values are in the manifests. The diagnostic panel has 24 sources and the confirmation panel 64, including 40 additional sources. Sources are excluded from training by canonical ID. Repeated draws are averaged within source before paired 2,000-resample bootstrap intervals. All physical measurements use native 20 Hz coordinates and fixed supplied geometry and states. The corrected P3 posterior is an inference model. Its labels are not independent ground truth.',
 'The native sampler uses 18 MAR passes and 50 DDPM steps. P0 and J3 share P3 plans. The released model has no contact input and is evaluated against the same external plans. Manual plans are heuristic templates. The physical probability curves describe virtual observations, not a required generated marginal. No model was trained or modified.','',
 '## Historical evidence and compatibility','',
 '| Evidence | Reuse and limitation |','|---|---|',
 '| Consolidation and issue register | Base 1ec2460; production native RIC, corrected P3 and P0/J3 deltas. |',
 '| Contact likelihood recovery and prior coherence | Rechecked with corrected P3 and temporal FFBS. Historical weak labels are not independent truth. |',
 '| Velocity-gated and loss-isolation reports | Historical evidence of suppression and conditioning confounds. No training arms were repeated. |',
 '| Uncertainty propagation and additive variance reports | Inform residual interpretation. Different variance schedules and masks preclude pooling numerical estimates. |',
 '| Verified PhysMARD and manuscript | Native direct xstart, sequence likelihood and temporal state semantics checked against code. Physical likelihood is composite and ground reference is fixed. |','',
 '## Geometry and contact','',
 f"Raw geometry KL {fmt(c['raw_kl'])}, mean contribution {fmt(c['mean_kl'])}, covariance contribution {fmt(c['covariance_kl'])} nats/foot. Mean posterior/prior coordinate SD {fmt(c['q_sd'])} / {fmt(c['p_sd'])}. The training floor is relu(KL−0.1) per foot, summed over feet. The weak validity screen passes {100*c['q_valid']['mean']:.1f}% / {100*c['p_valid']['mean']:.1f}% of posterior/prior samples.",
 f"Prior mean versus posterior mean changes measurement log partition by {fmt(gc['prior_mean'])} nats/frame. Vertical motion offsets +5/−5 cm relative to the fixed ground change it by {fmt(gc['ground_plus_5cm'])} / {fmt(gc['ground_minus_5cm'])}. These are likelihood sensitivities and cannot establish anatomical accuracy.",
 f"On 40 sources outside the diagnostic panel, the prior exceeds a stationary transition-frequency control by {fmt(cp['prior_minus_stationary_transition_logp_per_frame'])} nats/frame. The control is estimated on the 24 diagnostic sources. Category-specific durations, occupancy and bilateral statistics are in contact_prior_summary.json.",
 'Synthetic full-chain accuracies are '+', '.join(f"{x['case']} {x['full_accuracy']:.3f}" for x in fx['synthetic'])+'. The first fixture used an inconsistent flat pitch and is retained for audit. The refined fixture uses the geometry-derived angle.','',
 '## Teacher forcing and conditioning','',
 '| Model | t | Correct MSE | Shifted minus correct MSE |','|---|---:|---:|---:|']
 for model in ('P0','J3'):
  for ti in (0,10,25,40,49):
   L.append(f"| {model} | {ti} | {fmt(t[f'{model}_t{ti}_mask1.0_correct']['mse'],5)} | {fmt(t[f'{model}_t{ti}_mask1.0_shifted']['minus_correct'],5)} |")
 L+=['','These are direct xstart estimates from matched q-noised targets with full masking. Endpoint NLL and reverse KL are separate per-token quantities in teacher_summary.json. The half-mask and absent/shuffled controls are also recorded. Counterfactual reconstruction error measures transmission relative to the original target and does not imply the edited plan is compatible.',
 f"The exact production full-mask physical estimator gives velocity NLL {fmt(est['P0_correct_physical']['velocity_nll'])} for P0 and {fmt(est['J3_correct_physical']['velocity_nll'])} for J3 per sequence. Correct and shifted plans, all three physical terms, and native corrupted-context MSE/VLB are reported separately in training_estimator_summary.json.",
 f"Within-token reversal at t=49 changes masked latent predictions by RMS {fmt(sig['P0_t49_within_token_reverse']['latent_changed_rms'],5)} for P0 and {fmt(sig['J3_t49_within_token_reverse']['latent_changed_rms'],5)} for J3 on changed tokens. A change in hidden features establishes transmission, not correct physical interpretation.",
 'Actual reverse-state moments against the forward-noised reference proxy are in reverse_noise.json on server storage. This comparison alone does not establish exposure bias.','',
 '## Native generation','',
 '| Setting | Stick cm/s | Episode cm | Root travel m | Swing m/s | Body m/s | Proxy event error s | Text cosine |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for name in ('recorded_24','ae_24',p0,j3,p45,j45,'gen_24_released_correct_cfg1','gen_24_released_correct_cfg4.5'):
  L.append('| '+name+' | '+' | '.join(fmt(mov(name,k)) for k in ('stick_cm_s','episode_cm','root_travel_m','swing_speed','body_speed','event_error_s','text_cosine'))+' |')
 L+=['','Intervals are source bootstrap 95% CIs. Event error matches onset/release events of a fixed-geometry height proxy to supplied states, with 0.5 s penalty for unmatched events. This is not independent annotation. The 10% movement warning is a screening margin. Source-paired effects and disjoint 40-source confirmation are in paired_effects.json and confirmation_new40.json.',
 'Re-inferred sticking speed and state reassignment are reported separately in motion_summary.json. The J3–P0 comparison is a checkpoint contrast, and cannot isolate one training term. Changed plans may be incompatible with the recorded motion. CFG changes text extrapolation under the native sampler. A difference between generated and reference motion also includes differences in intent and stochasticity.','',
 '## Disjoint confirmation','',
 'The 40 sources outside the diagnostic panel provide the independent source check. Each setting uses one matched draw.',
 '| Setting | Stick cm/s | Root travel m | Swing m/s | Text cosine |',
 '|---|---:|---:|---:|---:|',
 *[f"| {name} | "+' | '.join(fmt(conf['summary'][name].get(k)) for k in ('stick_cm_s','root_travel_m','swing_speed','text_cosine'))+' |'
  for name in ('gen_64_P0_correct_cfg1','gen_64_J3_correct_cfg1','gen_64_P0_correct_cfg4.5','gen_64_J3_correct_cfg4.5')],
 f"J3 minus P0 at CFG1 changes sticking speed by {fmt(conf['effects']['gen_64_J3_correct_cfg1 minus gen_64_P0_correct_cfg1']['stick_cm_s'])} cm/s and root travel by {fmt(conf['effects']['gen_64_J3_correct_cfg1 minus gen_64_P0_correct_cfg1']['root_travel_m'])} m.",
 '',
 '## Contact execution controls','',
 '| Model / supplied plan | Proxy contact F1 | Event error s | Reassigned fraction | Re-inferred stick cm/s |',
 '|---|---:|---:|---:|---:|',
 *[f"| {model} / {mode} | "+' | '.join(fmt(mov(f'gen_24_{model}_{mode}_cfg1',k)) for k in
    ('contact_proxy_f1','event_error_s','state_reassignment_fraction','reinferred_stick_cm_s'))+' |'
   for model in ('P0','J3') for mode in ('correct','shifted','manual','prior','shuffled','absent')],
 'Plans differ across rows, so fixed-state speed denominators also differ. Re-inference can select low-speed intervals and conceal violations. The planar standing and sliding templates have constructive feasibility checks in plan_contracts.json; other manual templates remain heuristic.',
 '',
 '## Native reverse trace','',
 'Sticking speed is in cm/s on seven matched sources per trace. Clean estimates retain committed MAR tokens. Each trace uses its own native trajectory and random stream.',
 '| Model | MAR0 t49 | MAR0 t0 | MAR8 t25 | MAR17 t0 | Final |',
 '|---|---:|---:|---:|---:|---:|',
 *[f"| {model} | "+' | '.join(fmt({'mean':100*q['source_mean']['mean'],'ci95':[100*v for v in q['source_mean']['ci95']]})
   if q else '—' for q in [p.get(f'gen_24_{model}_correct_cfg1_d0_trace_'+step,{}).get('stick_speed')
    for step in ('mar0_t49_xstart','mar0_t0_xstart','mar8_t25_xstart','mar17_t0_xstart','final')])+" |"
   for model in ('P0','J3')], '',
 f"On 24 sources, AE minus recorded sticking speed is {fmt(e.get('ae_24 minus recorded_24',{}).get('stick_cm_s'))} cm/s. This is a paired intrinsic reconstruction difference.",
 '',
 '## Physical probability screens','',
 'The following table reports pooled standardized mean and SD on the same trace sources. Each entry is mean / SD. Signed components use Gaussian targets. Horizontal magnitudes use the Rayleigh distribution induced by two isotropic Gaussian components. Coverage, tails, NLL, episode dispersion and quantiles are in physical_distributions.json.',
 '', '| Residual | Recorded | AE | Teacher t25 | Reverse MAR8 t25 xstart | Final CFG1 | First screen divergence* |',
 '|---|---:|---:|---:|---:|---:|---|']
 levels=['recorded_24_tracepanel','ae_24_tracepanel','teacher_P0_t25_tracepanel','gen_24_P0_correct_cfg1_d0_trace_mar8_t25_xstart','gen_24_P0_correct_cfg1_d0_tracepanel']
 def bad(q):
  return abs(q['standardized_mean'])>.5 or not .8<=q['standardized_sd']<=1.2
 screens={}
 for name in __import__('physical').NAMES:
  cells=[];first='none'
  for level in levels:
   q=p.get(level,{}).get(name)
   cells.append('—' if not q else f"{q['standardized_mean']:.2f} / {q['standardized_sd']:.2f}")
   if q and bad(q) and first=='none':first=level
  screens[name]=dict(verdict='FAIL' if first!='none' else 'PARTIAL',first_screen_divergence=first,
    scope='Exploratory bias/spread screen only, not a required marginal distribution')
  L.append('| '+name+' | '+' | '.join(cells)+' | '+first+' |')
 gates['G7']['residual_screens']=screens
 dump(HERE/'gate_status.json',gates)
 L+=['','*Exploratory screen uses |standardized mean| >0.5 or SD outside 0.8–1.2. It was selected for summarization after data collection and has no scientific acceptance status. Coverage and tails must be inspected alongside it. The reverse column is a hybrid clean estimate at a real native sampling step, with previously committed tokens retained. Stages are not a unique causal decomposition. The trace panel has seven sources.',
 'Penetration is measured geometrically. No penetration likelihood is active in the evaluated P3 configuration. Physical residual figures show empirical density, Q–Q and ECDF against target curves. A mismatch at recorded motion can arise from geometry, floor reference, noise or likelihood specification.','',
 '## Component verdicts','', '| Component | Verdict | Evidence and scope |','|---|---|---|']
 for k,v in gates.items():L.append(f"| {k} | {v['verdict']} | {v['evidence']} |")
 L+=['','## Failure attribution matrix','',
 '| Component | Mechanism and evidence | Confidence | Smallest justified next action |','|---|---|---|---|',
 '| Geometry prior | Mean/covariance disagreement with inferred posterior; matched log-partition control favors posterior geometry. | Moderate for disagreement, low for anatomical cause | Obtain independent foot geometry or calibrated surface measurements. |',
 '| Geometry posterior | Synthetic support inversion has rank two; encoder is sensitive to vertical offsets. Real anatomy and ground reference are confounded. | Low for real accuracy | Validate on repeated calibrated foot observations. |',
 '| Contact posterior | Full-chain synthetic slide accuracy is lower than edge-only; the prior is deliberately standing text in this control. | Moderate in fixture | Repeat with independently labeled sliding intervals and matched text. |',
 '| Contact prior | Positive text score and stationary-control advantage coexist with category duration and bilateral discrepancies. | Moderate for score, low for timing truth | Validate event timing on independent labels. |',
 '| Denoiser / conditioning | Correct-plan teacher advantage is stronger in P0 at high noise. Phase and unilateral interventions localize signal transmission. | Moderate for paired inputs | Use feasible independent plans to test semantic execution. |',
 '| Native generation | Fixed-plan sticking errors and motion changes persist; CFG increases error on matched samples. | High for measured contrast, limited for cause | Compare motion-preserving adherence on independent contact annotations. |',
 '| Representation / likelihood | AE and recorded residuals are separately measured. Virtual targets can disagree before generation. | Moderate for measured floor, low for a defect | Calibrate observation geometry and tolerances on independent measurements. |','',
 '## Limitations','',
 'No independent seven-state labels or ground-truth anatomy are available for the HumanML panel. The separate UnderPressure screen uses approximate cross-domain landmarks and binary loading labels. Text cosine is an embedding proxy. Checkpoint differences bundle training changes. Geometry posterior and path scores share model assumptions. The 40-source disjoint confirmation is small per category. Source bootstrap intervals do not cover training-seed uncertainty. Physical target distributions need not be generated marginals. No production behavior, checkpoints or training were changed.','',
 '## Artifacts','',
 f'Large arrays, per-motion residual CSV and videos are under {STORE}. Video checksums and selection rules are in video_index/index.json and video_index/contrasts.json. Compact metrics, figures, manifests and scripts are committed here.']
 if (R/'extended_summary.json').exists():
  from extended_summary import render
  L+=render()
 (HERE/'REPORT.md').write_text('\n'.join(L)+'\n')
 # Preserve every existing issue ID and closure criterion.
 reg=ROOT/'ISSUE_REGISTER.md';txt=reg.read_text();tag='\n## Component validation evidence — research/component-validation-pipeline'
 if tag in txt:txt=txt.split(tag)[0].rstrip()+'\n'
 txt+='\n'+tag+'\n\n'
 txt+=('The frozen component campaign adds source-clustered evidence without closing existing issues. '
  'See research/component_validation_pipeline/REPORT.md and gate_status.json. '
  f"Correct-text posterior-path advantage is {fmt(c['text_prior_advantage'])} nats/frame, and geometry prior coverage is {100*c['coverage95']['mean']:.1f}%. "
  'The separate UnderPressure binary loading screen adds cross-domain evidence for contact inference without resolving seven-state semantics. CC-01 remains scoped to its historical continuation; CC-02 gains paired teacher-forcing evidence, and CC-03 retains the execution gap. '
  'PE-01–04 gain fixed-plan speed, clearance and distribution screens. PE-05 remains limited by the inactive penetration likelihood. CP-01–03 retain independent-label and geometry caveats. LO-06–07 retain the virtual-likelihood distinction. TE-01 gains native trace evidence without a controlled training-term attribution. '
  'Fixed-plan residuals, movement and CFG contrasts are reported separately from re-inferred states.\n')
 reg.write_text(txt)
 # Publish hashes and sizes of server artifacts without committing motion archives.
 artifacts=[]
 for f in sorted(STORE.rglob('*')):
  if f.is_file() and f.name not in ('pipeline_state.json','followup_state.json','report_complete.json','report_v2_complete.json') and '/logs/' not in str(f):
   artifacts.append(dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)))
 dump(HERE/'manifests'/'artifact_manifest.json',artifacts)
 for name in ('pipeline_state.json','followup_state.json'):
  if (STORE/name).exists():dump(HERE/name,read(STORE/name))
 decisions=read(STORE/'followup_state.json').get('decisions',[]) if (STORE/'followup_state.json').exists() else []
 if (STORE/'extended_decisions.json').exists():decisions+=read(STORE/'extended_decisions.json')
 dump(HERE/'decision_log.json',decisions)
 result=dict(gates=list(gates),artifact_files=len(artifacts),generated=datetime.datetime.now(datetime.timezone.utc).isoformat())
 dump(R/'report_complete.json',result);dump(STORE/'report_complete.json',result)
 if (STORE/'extended_summary_complete.json').exists() and (STORE/'extended_plots_complete.json').exists():
  dump(STORE/'report_v2_complete.json',result)
 print('report complete',flush=True)
if __name__=='__main__':main()
