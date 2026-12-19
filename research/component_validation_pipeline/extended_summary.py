"""Summarize targeted source-matched interventions without rerunning models."""
from common import *
from cv_stats import ci
from collections import defaultdict
def read(p):return json.loads(Path(p).read_text())
def fmt(v,scale=1):
 if not v or v.get('mean') is None:return '—'
 return f"{v['mean']*scale:.2f} [{v['ci95'][0]*scale:.2f}, {v['ci95'][1]*scale:.2f}]"
def precise(v):
 if not v or v.get('mean') is None:return '—'
 return f"{v['mean']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]"
def build():
 out={}
 for panelname in ('diagnostic','new40'):
  for model in ('P0','J3'):
   key=f'{panelname}_{model}'
   d=read(STORE/f'factorial_{key}'/'summary.json')
   out['factorial_'+key]=dict(summary={k:{m:v.get(m) for m in ('stick_cm_s','root_travel_m','episode_cm','swing_speed')} for k,v in d['summary'].items()},
    effects={k:{m:v.get(m) for m in ('stick_cm_s','root_travel_m','episode_cm','swing_speed')} for k,v in d['effects'].items()})
   f=STORE/f'feasible_execution_{key}'
   rows=read(f/'cases.json')
   by={(r['source'],r['mode']):r for r in rows};ids=sorted({r['source'] for r in rows})
   def contrast(terms):
    return ci([sum(w*by[i,mode][metric] for w,mode,metric in terms) for i in ids])
   timing=contrast([(1,'hop_early','early_left_height'),(-1,'hop_early','late_left_height'),
    (-1,'hop_late','early_left_height'),(1,'hop_late','late_left_height')])
   lateral=contrast([(1,'left_hop','early_left_height'),(-1,'left_hop','early_right_height'),
    (-1,'hop_early','early_left_height'),(1,'hop_early','early_right_height')])
   slide=contrast([(1,'slide','root_travel_m'),(-1,'stick','root_travel_m')])
   out['feasible_'+key]=dict(n=len(ids),timing_height_m=timing,lateral_height_m=lateral,slide_root_m=slide,
    stick_speed=ci([by[i,'stick']['pad_speed_cm_s'] for i in ids]),
    slide_speed=ci([by[i,'slide']['pad_speed_cm_s'] for i in ids]),
    stick_root=ci([by[i,'stick']['root_travel_m'] for i in ids]),
    slide_root=ci([by[i,'slide']['root_travel_m'] for i in ids]))
 sensor=read(STORE/'sensor_contact_transfer_cases.json')
 groups=defaultdict(lambda:defaultdict(list))
 for r in sensor:groups[r['subject'],r['sequence']][r['method']].append(r)
 out['sensor_paired']={f'full_minus_{other}':{m:ci([np.mean([r[m] for r in v['full']])-np.mean([r[m] for r in v[other]])
  for v in groups.values()]) for m in ('f1','brier','log_loss')} for other in ('physical_only','prior_only')}
 dump(HERE/'results'/'extended_summary.json',out)
 decisions=[
  dict(observed='Geometry encoder fails known-support synthetic coverage while identifiable linear inversion succeeds',
   alternatives='Synthetic support identities are unavailable to the encoder; real anatomical accuracy remains unmeasured',
   diagnostic='Rank and noise/ground-offset controls',verdict='Identifiability limited; real geometry unresolved',
   next_action='Obtain calibrated support positions on real feet'),
  dict(observed='Independent binary sensor transfer and prior/physical-only controls evaluated',
   alternatives='Approximate landmark mapping, domain shift, and coarse text affect agreement',
   diagnostic='Matched UnderPressure binary loading windows',verdict='Binary information useful; seven-state truth unresolved',
   next_action='Collect synchronized independently labeled sticking/sliding intervals'),
  dict(observed='Native reference-context, reverse initialization, and direct/reverse contrasts measured on disjoint sources',
   alternatives='Oracle context and q-noising supply reference information; generated state errors interact',
   diagnostic='Matched factorial interventions',verdict='Context and reverse effects depend on checkpoint and setting',
   next_action='Validate on independent feasible contact trajectories before changing sampling'),
  dict(observed='Feasible planar foot plans tested with matched text and noise',
   alternatives='Whole-body feasibility and text neutrality are unverified',
   diagnostic='Timing, laterality and slide contrasts',verdict='Execution screen only',
   next_action='Use independently measured whole-body counterfactuals to establish semantic execution')]
 decisions[1]['measurements']=out['sensor_paired']
 decisions[2]['measurements']={k:v['effects']['fullmask_q25_reverse minus fullmask_q25_direct']['stick_cm_s']
  for k,v in out.items() if k.startswith('factorial_')}
 decisions[3]['measurements']={k:{m:v[m] for m in ('timing_height_m','lateral_height_m','slide_root_m')}
  for k,v in out.items() if k.startswith('feasible_')}
 dump(STORE/'extended_decisions.json',decisions)
 dump(STORE/'extended_summary_complete.json',dict(keys=list(out)))
 return out
def render():
 d=read(HERE/'results'/'extended_summary.json');L=['','## Targeted component and stage interventions','',
 'All intervals below are 95% bootstrap intervals over source motions unless noted. The 40-source panel excludes the 24 diagnostic sources.','',
 '### Context and reverse process','',
 'The native49 contrast changes visible reference versus generated context during native sampling. The q25 versus Gaussian25 contrast changes initialization at the same starting timestep with a fixed context; q25 is a forward-noised reference proxy. The full-mask contrast compares direct clean prediction with actual reverse sampling from that same q25 state. These effects are not additive. Negative reference-minus-generated means lower sticking speed with reference context.','',
 '| Panel/model | Native reference − generated (cm/s) | q25 − Gaussian25, reference (cm/s) | Full-mask reverse − direct (cm/s) | Native reference − generated root travel (m) |',
 '|---|---:|---:|---:|---:|']
 for p in ('diagnostic','new40'):
  for m in ('P0','J3'):
   e=d[f'factorial_{p}_{m}']['effects']
   a=e['native49_reference minus native49_generated'];b=e['q25_reference minus gaussian25_reference'];c=e['fullmask_q25_reverse minus fullmask_q25_direct']
   L.append(f"| {p} {m} | {fmt(a['stick_cm_s'])} | {fmt(b['stick_cm_s'])} | {fmt(c['stick_cm_s'])} | {fmt(a['root_travel_m'])} |")
 L+=['','Reference context reduces P0 native sticking error on both panels. The J3 context contrast is uncertain and its root travel changes. Reverse sampling worsens the full-mask q25 sticking metric for both models. The q/Gaussian comparison mixes reference information with initialization distribution and does not establish exposure bias.','',
 '### Feasible plan execution','',
 'Constant neutral text, geometry and noise are matched. Plans have constructive planar foot trajectories; whole-body feasibility is unverified. Timing is the early-minus-late left-foot height response to early versus late hops. Lateral response is the left-minus-right early height contrast for unilateral versus bilateral hops. Positive timing/lateral values indicate the requested direction.','',
 '| Panel/model | Timing (m) | Lateral (m) | Slide − stick root travel (m) | Stick speed (cm/s) |',
 '|---|---:|---:|---:|---:|']
 for p in ('diagnostic','new40'):
  for m in ('P0','J3'):
   x=d[f'feasible_{p}_{m}']
   L.append(f"| {p} {m} | {precise(x['timing_height_m'])} | {precise(x['lateral_height_m'])} | {fmt(x['slide_root_m'])} | {fmt(x['stick_speed'])} |")
 L+=['','The constructed hop has mean airborne height 0.147 m in the seven-frame window. The ideal timing contrast is 0.294 m and lateral contrast 0.147 m. These are planar-foot reference values, with whole-body feasibility unverified. Sliding permits movement and does not require a prescribed speed.','',
 '### Independent binary loading screen','',
 'UnderPressure is an InterDigital product. See Mourot et al. (2022), https://doi.org/10.1111/cgf.14635, and the source license. Official S8–S10 held-out insole labels were evaluated on 90 existing windows from 66 sequences. Approximate Xsens-to-HumanML ankle/toe mapping and coarse text limit transfer. Binary loading cannot validate seven-state semantics. Sequence-level bootstrap intervals do not account for having only three subjects.','',
 '| Method | F1 | Brier | Log loss |','|---|---:|---:|---:|']
 sensor=read(HERE/'results'/'sensor_contact_transfer.json')['summary']
 for k in ('full','physical_only','prior_only'):
  L.append(f"| {k} | {fmt(sensor[k]['f1'])} | {fmt(sensor[k]['brier'])} | {fmt(sensor[k]['log_loss'])} |")
 for k,v in d['sensor_paired'].items():
  L.append(f"\n{k} F1: {fmt(v['f1'])}; Brier: {fmt(v['brier'])}.")
 L+=['','The full chain improves binary F1 and Brier over the prior-only control, while log loss can be worse. This is a cross-domain screen, not independent validation of stick/slide or anatomical states.','',
 '### Identifiability and contact evidence','']
 g=read(HERE/'results'/'geometry_identifiability.json')['summary']['noise0.0_offset0.0']
 L.append(f"Synthetic known anatomy, 128 fixtures: all support points identifiable in {fmt(g['all_points_identifiable'],100)}% of fixtures. Encoder error {fmt(g['posterior_error'])} geometry units versus anatomical-mean error {fmt(g['anatomical_mean_error'])}. Linear inversion error on identifiable fixtures {g['ls_error']['mean']:.2e}. The encoder sees ankle/toe observations without support identities, and real anatomical accuracy remains unknown.")
 gp=read(HERE/'results'/'geometry_prior_controls.json')
 L.append(f"\nGeometry posterior between-mean SD / within RMS SD: {gp['posterior']['between_mean_sd']:.3f} / {gp['posterior']['within_rms_sd']:.3f}. Prior: {gp['prior']['between_mean_sd']:.3f} / {gp['prior']['within_rms_sd']:.3f}. Weak invalid sample fraction: {fmt(gp['prior_invalid'],100)}%. Prompt contrasts are reported in geometry_prior_controls.json.")
 c=read(HERE/'results'/'contact_evidence.json')['summary']
 L.append(f"\nThe 64-source composite posterior-path versus shifted-path score advantage is {fmt(c['base']['posterior_minus_shifted'])} nats/frame. It is model-relative, not independent ground truth. Halving velocity SD changes log partition by {fmt(c['velocity_sd_x0.5']['logz_minus_base'])} nats/frame; doubling changes it by {fmt(c['velocity_sd_x2']['logz_minus_base'])}. Different SDs change normalizers and density units.")
 norm=read(HERE/'results'/'contact_normalization.json')['summary']['base']
 L.append(f"\nBase composite log partition per scalar physical observation is {fmt(norm['logz_per_scalar_observation'])} nats. Expected frame and velocity log densities per scalar are {fmt(norm['frame_logp_per_scalar'])} and {fmt(norm['velocity_logp_per_scalar'])}. These densities depend on measurement units.")
 prior=read(HERE/'results'/'prior_coherence.json')['results']
 L+=['','| Prompt | Left contact | Right contact | Bilateral alternation | Air episodes |','|---|---:|---:|---:|---:|']
 for prompt in ('A person stands still.','A person walks forward.','A person runs forward.',
   'A person stands on their left leg.','A person stands on their right leg.',
   'A person jumps once and lands.','A person jumps repeatedly.','A person slides across the floor.'):
  v=prior['base|'+prompt]
  L.append('| '+prompt+' | '+' | '.join(f"{v[k]['mean']:.2f}" for k in ('left_contact','right_contact','bilateral_alternation','air_episodes'))+' |')
 w=prior['base|A person walks forward.'];wl=prior['base|A person stands on their left leg.'];wr=prior['base|A person stands on their right leg.']
 L.append(f"\nWalking bilateral alternation is {w['bilateral_alternation']['mean']:.3f}, versus {w['independent_time_shuffle_alternation']['mean']:.3f} after independent right-foot time shuffling. Left-leg and right-leg prompts yield left/right contact fractions {wl['left_contact']['mean']:.3f}/{wl['right_contact']['mean']:.3f} and {wr['left_contact']['mean']:.3f}/{wr['right_contact']['mean']:.3f}. The prior samples feet independently conditional on text and geometry, limiting explicit joint phase control. These prompt tests have no independent action labels.")
 trace=read(HERE/'results'/'physical_trace_matched.json')['J3']
 L+=['','### J3 matched physical trace','',
 'Standardized mean / SD on the same trace sources. The reverse column is a clean estimate with committed tokens retained. This screen is descriptive of virtual observation targets.', '',
 '| Residual | Recorded | AE | Teacher t25 | Reverse clean | Final |','|---|---:|---:|---:|---:|---:|']
 stages=('recorded','ae','teacher_t25','reverse_clean','final')
 for name in trace['levels']['recorded']:
  cells=[]
  for stage in stages:
   v=trace['levels'][stage].get(name)
   cells.append('—' if v is None else f"{v['standardized_mean']:.2f} / {v['standardized_sd']:.2f}")
  L.append('| '+name+' | '+' | '.join(cells)+' |')
 L+=['','Synthetic contact controls isolate frame/edge/prior effects in contact_identifiability.json. Prior coherence tests compare 32 draws per prompt and geometry perturbation; pooled occupancy alone cannot establish timing or laterality. See prior_coherence.json for event and bilateral statistics.']
 return L
if __name__=='__main__':build()
