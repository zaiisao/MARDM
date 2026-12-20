"""Build compact evidence tables from completed result files."""
from common import *
def fmt(v):
 if not v or v.get('mean') is None:return 'unavailable'
 a,b=v['ci95'];return f"{v['mean']:.4g} [{a:.4g}, {b:.4g}] (n={v['n']})"
def result(name):return read(HERE/'results'/f'{name}.json')
def main():
 ledger=read(HERE/'repair_ledger.json')
 rows=[]
 def row(label,v):rows.append(f'| {label} | {fmt(v)} |')
 g=result('geometry_confirmation_A')
 for k in ('kl','coverage','invalid','logz'):row('Geometry mean · '+k,g['paired'][k])
 row('Geometry integration · penetration max (m)',result('geometry_downstream_development')['paired']['penetration_max_m'])
 c=result('geometry_cov_development')
 for k in ('kl','coverage','invalid','logz'):row('Geometry covariance · '+k,c['paired'][k])
 row('Bilateral prior vs independent · nats/transition',result('contact_development')['paired']['coupled_minus_independent'])
 row('Cross-lag vs independent · nats/foot-transition',result('contact_lag_development')['paired']['independent'])
 p=result('contact_phase_development')
 row('Relative phase vs constant · nats/foot-transition',p['paired_score'])
 row('Relative phase · occupancy error change',p['paired_phase_error'])
 for k,v in result('sensor_development')['paired'].items():row('Binary temperature · '+k,v)
 for label,name,keys in [
  ('Context-only','generator_development',('timing_m','laterality_m','stick_cm_s','text_cosine')),
  ('Global retiming','retimed_development',('timing_response','event_error_s','stick_cm_s','swing_speed')),
  ('Paired local','paired_local_development',('timing_response','event_error_s','stick_cm_s','swing_speed','text_cosine'))]:
  d=result(name)
  for k in keys:row(label+' · '+k,d['paired'][k])
 for name in ('shared_noise_development',):
  if (HERE/'results'/f'{name}.json').exists():
   for k,v in result(name)['paired'].items():row('Shared noise · '+k,v)
 for k,v in result('shared_noise_diagnostic_development')['paired']['49'].items():row('Shared noise t49 contrast · '+k,v)
 history=['| Repair | Decision | Evidence |','|---|---|---|']
 for x in ledger:history.append(f"| {x['repair']} | {x['decision']} | {x['evidence'].replace(str(HERE)+'/','')} |")
 local=result('paired_local_development')
 report="""# PhysMARD component repair and validation

## Outcome

The geometry mean adapter improved agreement with the frozen posterior on 128 independent confirmation sources. Its native-generation integration screen did not pass. The optional aligned reordering defect was corrected and its contract tests passed. The original P0/P3 generation configuration remains the accepted integrated baseline unless the ledger records a later scoped promotion. No joint training was launched.

The experiments do not establish anatomical accuracy, seven-state contact truth, or successful free-running physical control. The remaining full gates retain their previous verdicts. A scoped result does not close an issue.

## Progress

| Component | Initial verdict | Iterations | Accepted | Current verdict | Remaining failure |
|---|---|---|---|---|---|
| Geometry posterior | G1 PARTIAL | Identifiability review | None | PARTIAL | Real anatomy and ground reference lack independent labels |
| Geometry prior | G2 FAIL | Mean, covariance, downstream | Mean consistency only | FAIL integrated | Coverage and downstream penetration |
| Contact posterior | G3 PARTIAL | Binary temperature | None | PARTIAL | Sliding and roll ambiguity, limited binary truth |
| Contact prior | G4 PARTIAL | Joint, lag, relative phase | None | PARTIAL | Weak temporal and bilateral execution |
| Diffusion | G5 PARTIAL | Five isolated timing/context fits | Optional reorder contract | PARTIAL | Teacher-forced response does not guarantee native execution |
| Generation | G6 FAIL | Four native repair screens | None | FAIL | Feasible plan timing and sticking |
| Physical factors | G7 PARTIAL | Reference review | None | PARTIAL | No independent calibrated observation noise |
| Movement | G8 FAIL | Native movement screens | None | FAIL | Physical adherence with preserved movement |

## Quantitative evidence

All changes below are repair minus comparator. Intervals are paired 2,000-resample source bootstrap 95% intervals except UnderPressure, which resamples sequences within the single development subject. Nats refer to the specified unit. Contact paths are P3-derived except binary loading labels.

| Comparison | Change and 95% interval |
|---|---|
""" + '\n'.join(rows) + """

Geometry mean fitting used 2,048 training sources and a fixed ridge penalty. Confirmation A prior coverage rose from """+f"{g['metrics']['baseline']['coverage']['mean']:.1%} to {g['metrics']['repair']['coverage']['mean']:.1%}"+""" against the nominal 95% ellipsoid. The improvement concerns posterior consistency. Native generation on 32 development sources increased maximum penetration by an interval whose upper bound exceeds the predeclared 0.01 m margin. The adapter remains opt-in for consistency studies and is not promoted for generation. The covariance candidate achieved closer coverage while worsening physical log-partition and invalid-sample frequency.

The contact alternatives use normalized transition distributions. Same-time coupling, cross-foot lag and length-relative phase did not demonstrate a held-out development gain against their respective calibrated controls. The lag model scored better than a shuffled-lag control, which supports some cross-foot information without establishing a useful improvement over the independent comparator. The original prior already has absolute positional encoding. It does not receive each requested sequence length.

The single temperature was fitted on UnderPressure S1–S6 and screened on S7. Brier and F1 deteriorated. Binary loading is a cross-domain proxy with approximate landmark mapping. No seven-state calibration or independent anatomical truth is implied.

The context-only adapter reduced masked MSE on the screened development hybrids at t=49 by """+fmt(result('generator_fit_diagnostic_development')['paired']['49'])+""" yet increased native sticking speed. Global retiming also failed to improve native timing. The paired-local intervention holds visible latent context, text, geometry, timestep and noise identical within each pair while changing a coherent masked target and its plan. Its native result is shown above. A calibrated contrast objective did not pass the paired development target gate. Its gradient calibration used eight training batches and a fixed coefficient. The native paired MSE decomposes into common-motion MSE and quarter-scaled difference MSE. At t=49 the common gradient was much larger than the difference gradient. A four-pair fixed-noise positive control increased projected gain from 0.0038 to 0.2713 after 300 steps. Sharing the noisy midpoint for both plans improved the held-out paired difference target, but native promotion still requires the full generation gate. The shared-noise candidate failed that gate. Its timing-response interval included zero, event error did not improve, and the text cosine lower bound crossed the non-inferiority margin. All generation screens use matched random streams, CFG=1 and native 18-pass/50-step sampling. Timing is a geometric proxy. These tests do not prove a unique cause of the remaining failure.

## Scoped fixes and regression

Optional hard pseudo reordering previously duplicated one foot key per token and used reordered indices for local attention. The corrected permutation retains both keys and attention neighborhoods in original time. Synthetic parity and native valid-query parity pass. Five existing contact geometry, transition and stationary-reference tests also passed. Default native generation does not enable hard pseudo reordering, so this fix cannot explain its failures. A historical frozen test asserts the old permutation and must be interpreted with that contract in mind.

## Limits and next actions

- Geometry posterior repair needs independently measured support identities and ground reference. Synthetic known-contact equations can identify offsets only with sufficient pitch variation and rank. Real unidentifiable offsets must remain uncertain.
- Geometry prior integration needs a separately validated physical compatibility model or independent geometry labels. The mean-only correction is not approved for integrated sampling.
- Seven-state contact repair needs independently annotated sliding and rolling intervals. Binary loading alone cannot distinguish them.
- Contact prior experiments used model-derived paths. The next useful test is independent bilateral event annotation for action and laterality, before another prior redesign.
- Generator repair needs a stronger independent contact-plan execution signal and a validation panel with verified feasible trajectories. Repeated native-MSE continuation on these proxy pairs is not justified by the screens. Larger joint training and arbitrary objective changes remain prohibited.
- Physical tolerances require independent observation-noise and ground-reference evidence. No variance inflation was performed. Remaining issues are open.

## Reproducibility

The protocol and split manifests define the gates before confirmation. See `repair_ledger.json` for per-repair provenance and `manifests/fits.json`, `manifests/screens.json`, `manifests/artifacts.json` and server case arrays for provenance. Historical 24-source results are regression evidence only. Confirmation A was used for the mean fit. B and C remain reserved because later development screens failed. The original baseline checkpoints were frozen. The one scoped production change is the optional reorder fix.
"""
 (HERE/'REPORT.md').write_text(report)
 decisions=['# Repair decision history','', 'Decisions are listed in execution order. Rejected candidates never replace the integrated baseline.','',*history,'',
  'Development gates prevented further confirmation for rejected candidates. Scoped geometry consistency acceptance and optional reorder correctness are independent of full generation acceptance.']
 (HERE/'DECISIONS.md').write_text('\n'.join(decisions)+'\n')
 prior=read(ROOT/'research/component_validation_pipeline/gate_status.json')
 notes={
  'G1':'No independent anatomy labels. No posterior promotion.',
  'G2':'Mean consistency improved on A, but native penetration screen failed. Integrated baseline retained.',
  'G3':'Binary temperature rejected on S7. Seven-state truth unavailable.',
  'G4':'Joint, lag and relative-phase corrections failed development gates.',
  'G5':'Optional reorder contract fixed. Native timing repair not established.',
  'G6':'All isolated generator candidates failed native development gates.',
  'G7':'Physical factors unchanged. Independent calibrated noise evidence unavailable.',
  'G8':'Native movement-preserving generation remains unestablished.'}
 dump(HERE/'gate_status.json',{k:dict(initial=prior[k]['verdict'],current=prior[k]['verdict'],note=notes[k]) for k in notes})
if __name__=='__main__':main()
