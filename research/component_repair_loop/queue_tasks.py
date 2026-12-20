from common import *
def run_queues(run,iteration,registry):
 covdev=HERE/'results/geometry_cov_development.json'
 def covgate(p):
  v=read(p)['paired']
  return v['kl']['ci95'][1]<0 and v['coverage']['mean']>=.05 and v['coverage']['ci95'][0]>0 and v['invalid']['ci95'][1]<=.01 and v['logz']['ci95'][0]>=-.1
 if run('cov_fit',['geometry_covariance.py','fit'],STORE/'geometry_cov_fit.json') and run(
  'cov_dev',['geometry_covariance.py','development'],covdev):
  if covgate(covdev):
   ok=run('cov_confirm_extract',['geometry.py','extract','--split','confirmation_B'],STORE/'geometry_confirmation_B.npz')
   ok=ok and run('cov_confirm',['geometry_covariance.py','confirmation_B'],HERE/'results/geometry_cov_confirmation_B.json')
   if ok:
    accepted=covgate(HERE/'results/geometry_cov_confirmation_B.json')
    iteration('geometry_covariance_v2','accepted_scoped' if accepted else 'rejected','results/geometry_cov_confirmation_B.json')
    if accepted:registry['geometry_prior'].update(accepted='mean v1 + covariance v2')
  else:
   iteration('geometry_covariance_v2','rejected_development','results/geometry_cov_development.json')
 else:registry['geometry_prior']['covariance_status']='blocked'
 p=HERE/'results/contact_development.json'
 stages=[('contact_train',['contact_prior.py','extract','--split','train'],STORE/'contact_train.npz'),
  ('contact_fit',['contact_prior.py','fit'],STORE/'contact_fit.json'),
  ('contact_dev_extract',['contact_prior.py','extract','--split','development'],STORE/'contact_development.npz'),
  ('contact_dev',['contact_prior.py','evaluate','--split','development'],p)]
 if all(run(*s) for s in stages):
  d=read(p);gain=d['paired']['coupled_minus_independent']['ci95'][0]
  alt=d['paired_discrepancy']['coupled_minus_baseline']['alternation']['ci95'][1]
  if gain>0 and alt<0:
   ok=run('contact_confirm_extract',['contact_prior.py','extract','--split','confirmation_B'],STORE/'contact_confirmation_B.npz')
   ok=ok and run('contact_confirm',['contact_prior.py','evaluate','--split','confirmation_B'],HERE/'results/contact_confirmation_B.json')
   if ok:
    c=read(HERE/'results/contact_confirmation_B.json')
    accept=(c['paired']['coupled_minus_independent']['ci95'][0]>0 and
     c['paired_discrepancy']['coupled_minus_baseline']['alternation']['ci95'][1]<0 and
     all(c['paired_discrepancy']['coupled_minus_baseline'][k]['mean']<=.05 for k in ('left','right')))
    decision='accepted_scoped' if accept else 'rejected'
    iteration('bilateral_prior_v1',decision,'results/contact_confirmation_B.json')
    registry['contact_prior'].update(status=decision,evidence='results/contact_confirmation_B.json')
  else:
   iteration('bilateral_prior_v1','rejected_development','results/contact_development.json')
   registry['contact_prior'].update(status='rejected_development',evidence='results/contact_development.json',
    reason='No demonstrated gain over independent calibration or alternation improvement; retain original prior.')
 else:registry['contact_prior'].update(status='blocked',reason='Contact prior stage failed or budget exhausted.')
 if run('reorder_test',['diagnostics/test_contact_reorder.py'],STORE/'reorder_test.json'):
  iteration('aligned_reorder_v1','accepted_scoped','diagnostics/test_contact_reorder.py')
  registry['diffusion'].update(reorder_fix='accepted_scoped',
   reorder_scope='Optional hard pseudo reordering only; default generation unchanged.')
 from sensor_queue import run_sensor
 run_sensor(run,iteration,registry)
 # Historical sources are regression evidence only.
 if run('geo_historical_extract',['geometry.py','extract','--split','historical'],STORE/'geometry_historical.npz'):
  run('geo_historical',['geometry.py','historical'],HERE/'results/geometry_historical.json')
 # A lagged interaction is distinct from a same-time pair potential.
 lagdev=HERE/'results/contact_lag_development.json'
 if run('lag_fit',['contact_lag.py','fit'],STORE/'contact_lag_fit.json') and run(
   'lag_dev',['contact_lag.py','evaluate','--split','development'],lagdev):
  def laggate(p):
   v=read(p)
   return (v['paired']['independent']['ci95'][0]>0 and
    v['discrepancy_change']['alternation']['ci95'][1]<0 and
    all(v['discrepancy_change'][k]['mean']<=.05 for k in ('left','right')))
  if laggate(lagdev):
   ok=run('lag_confirm_extract',['contact_prior.py','extract','--split','confirmation_B'],STORE/'contact_confirmation_B.npz')
   ok=ok and run('lag_confirm',['contact_lag.py','evaluate','--split','confirmation_B'],HERE/'results/contact_lag_confirmation_B.json')
   if ok:
    accept=laggate(HERE/'results/contact_lag_confirmation_B.json')
    iteration('cross_lag_prior_v1','accepted_scoped' if accept else 'rejected','results/contact_lag_confirmation_B.json')
  else:iteration('cross_lag_prior_v1','rejected_development','results/contact_lag_development.json')
 # Native generation is required before integrating the geometry adapter.
 if run('geometry_downstream_dev',['geometry_downstream.py','development'],HERE/'results/geometry_downstream_development.json'):
  v=read(HERE/'results/geometry_downstream_development.json')
  def geodown(v):
   p=v['paired'];m=v['movement_margin']
   return (p['stick_cm_s']['ci95'][1]<=5 and p['penetration_max_m']['ci95'][1]<=.01 and
    p['text_cosine']['ci95'][0]>=-.02 and all(m[k]['mean']>=0 for k in m))
  if geodown(v):
   if run('geometry_downstream_confirm',['geometry_downstream.py','confirmation_B'],HERE/'results/geometry_downstream_confirmation_B.json',7200):
    accept=geodown(read(HERE/'results/geometry_downstream_confirmation_B.json'))
    iteration('geometry_mean_integration','accepted_scoped' if accept else 'rejected','results/geometry_downstream_confirmation_B.json')
    registry['geometry_prior']['integration_status']='accepted_scoped' if accept else 'rejected'
  else:
   iteration('geometry_mean_integration','rejected_development','results/geometry_downstream_development.json')
   registry['geometry_prior'].update(accepted='P3 original for integrated generation; mean v1 scoped to posterior consistency',integration_status='rejected_development')
 run_phase(run,iteration,registry)
 run_generator(run,iteration,registry)
 run_retimed(run,iteration,registry)
 run_local(run,iteration,registry)
 run_contrast(run,iteration,registry)
 run_shared(run,iteration,registry)

def run_generator(run,iteration,registry):
 if not run('generator_train',['generator.py','extract','--split','train'],STORE/'generator_train.npz',7200):
  registry['generation'].update(status='blocked',reason='Training hybrid extraction did not finish.')
  return
 z=np.load(STORE/'generator_train.npz')
 if len(z['ids'])<64:
  iteration('context_adapter_v1','rejected_screen','Training hybrid count below 64/256')
  registry['generation'].update(status='rejected_screen')
  return
 if not run('generator_fit',['generator.py','fit'],STORE/'generator_fit.json',7200):
  registry['generation'].update(status='blocked',reason='Isolated adapter fit failed or timed out.')
  return
 if not run('generator_dev',['generator_eval.py','development'],HERE/'results/generator_development.json',7200):
  registry['generation'].update(status='blocked',reason='Native development evaluation failed or timed out.')
  return
 def gate(v):
  p=v['paired'];m=v['movement_margin']
  return (p['timing_m']['ci95'][0]>0 and p['laterality_m']['ci95'][0]>0 and
   p['stick_cm_s']['mean']<0 and p['penetration_max_m']['ci95'][1]<=.01 and
   p['text_cosine']['ci95'][0]>=-.02 and all(m[k]['mean']>=0 for k in m))
 if not gate(read(HERE/'results/generator_development.json')):
  iteration('context_adapter_v1','rejected_development','results/generator_development.json')
  registry['generation'].update(status='rejected_development',evidence='results/generator_development.json')
  registry['diffusion'].update(status='rejected_development')
  registry['movement'].update(status='no_promoted_generator')
  return
 def regression_gate(v):
  p=v['paired'];m=v['movement_margin']
  return (p['stick_cm_s']['ci95'][1]<=5 and p['penetration_max_m']['ci95'][1]<=.01 and
   p['text_cosine']['ci95'][0]>=-.02 and all(x['mean']>=0 for x in m.values()))
 if not all(run('generator_reg_'+split,['generator_regression.py',split],HERE/f'results/generator_regression_{split}.json',7200)
    for split in ('historical','development')):return
 if not all(regression_gate(read(HERE/f'results/generator_regression_{split}.json')) for split in ('historical','development')):
  iteration('context_adapter_v1','rejected_regression','results/generator_regression_development.json')
  registry['generation'].update(status='rejected_regression',accepted='P0');return
 if run('generator_confirm',['generator_eval.py','confirmation_C'],HERE/'results/generator_confirmation_C.json',14400):
  accept=gate(read(HERE/'results/generator_confirmation_C.json'))
  decision='accepted_scoped' if accept else 'rejected'
  iteration('context_adapter_v1',decision,'results/generator_confirmation_C.json')
  registry['generation'].update(status=decision,evidence='results/generator_confirmation_C.json')

def run_retimed(run,iteration,registry):
 if not run('retimed_contract',['retimed.py','test'],STORE/'retimed_contract.json'):
  registry['generation'].update(status='blocked',reason='Native RIC warp contract failed or budget exhausted.')
  return
 if not run('retimed_train',['retimed.py','extract','--split','train'],STORE/'retimed_train.npz',7200):
  registry['generation'].update(status='blocked',reason='Retimed training extraction blocked.')
  return
 if len(np.load(STORE/'retimed_train.npz')['indices'])<128:
  iteration('retimed_adapter_v2','rejected_screen','Insufficient screened retimed examples')
  return
 if not run('retimed_fit',['retimed.py','fit'],STORE/'retimed_fit.json',7200):return
 if not run('retimed_dev',['retimed_eval.py','development'],HERE/'results/retimed_development.json',7200):return
 def gate(v):
  p=v['paired'];m=v['movement_margin']
  return (p['timing_response']['n']>=12 and p['timing_response']['ci95'][0]>0 and
   p['event_error_s']['ci95'][1]<0 and p['stick_cm_s']['ci95'][1]<=5 and
   p['penetration_max_m']['ci95'][1]<=.01 and p['text_cosine']['ci95'][0]>=-.02 and
   all(m[k]['mean']>=0 for k in m))
 if not gate(read(HERE/'results/retimed_development.json')):
  iteration('retimed_adapter_v2','rejected_development','results/retimed_development.json')
  registry['generation'].update(status='rejected_development',accepted='P0',evidence='results/retimed_development.json',
   reason='Neither context-only nor retimed adapter passed native generation gates.')
  return
 if not run('retimed_hist',['retimed_eval.py','historical'],HERE/'results/retimed_historical.json',7200):return
 if not gate(read(HERE/'results/retimed_historical.json')):
  iteration('retimed_adapter_v2','rejected_regression','results/retimed_historical.json');return
 if run('retimed_confirm',['retimed_eval.py','confirmation_C'],HERE/'results/retimed_confirmation_C.json',14400):
  accept=gate(read(HERE/'results/retimed_confirmation_C.json'))
  iteration('retimed_adapter_v2','accepted_scoped' if accept else 'rejected','results/retimed_confirmation_C.json')
  registry['generation'].update(status='accepted_scoped' if accept else 'rejected',accepted=str(STORE/'retimed_contact_delta.pt') if accept else 'P0')

def run_phase(run,iteration,registry):
 if not run('phase_fit',['contact_phase.py','fit'],STORE/'contact_phase_fit.json'):return
 if not run('phase_dev',['contact_phase.py','evaluate'],HERE/'results/contact_phase_development.json'):return
 def gate(v):return v['paired_score']['ci95'][0]>0 and v['paired_phase_error']['ci95'][1]<0
 if not gate(read(HERE/'results/contact_phase_development.json')):
  iteration('relative_phase_prior_v1','rejected_development','results/contact_phase_development.json')
  registry['contact_prior']['phase_status']='rejected_development';return
 ok=run('phase_confirm_extract',['contact_prior.py','extract','--split','confirmation_B'],STORE/'contact_confirmation_B.npz')
 if ok and run('phase_confirm',['contact_phase.py','evaluate','--split','confirmation_B'],HERE/'results/contact_phase_confirmation_B.json'):
  accept=gate(read(HERE/'results/contact_phase_confirmation_B.json'))
  iteration('relative_phase_prior_v1','accepted_scoped' if accept else 'rejected','results/contact_phase_confirmation_B.json')
  registry['contact_prior']['phase_status']='accepted_scoped' if accept else 'rejected'

def run_local(run,iteration,registry):
 if not run('local_train',['paired_local.py','extract','--split','train'],STORE/'paired_local_train.npz',7200):return
 if len(np.load(STORE/'paired_local_train.npz')['indices'])<64:
  iteration('paired_local_v3','rejected_screen','Fewer than 64 physically screened pairs');return
 if not run('local_fit',['paired_local.py','fit'],STORE/'paired_local_fit.json',7200):return
 if not run('local_dev',['paired_local_eval.py','development'],HERE/'results/paired_local_development.json',7200):return
 def gate(v):
  p=v['paired'];m=v['movement_margin']
  return (p['timing_response']['n']>=12 and p['timing_response']['ci95'][0]>0 and
   p['event_error_s']['ci95'][1]<0 and p['stick_cm_s']['ci95'][1]<=5 and
   p['penetration_max_m']['ci95'][1]<=.01 and p['text_cosine']['ci95'][0]>=-.02 and
   all(m[k]['mean']>=0 for k in m))
 if not gate(read(HERE/'results/paired_local_development.json')):
  iteration('paired_local_v3','rejected_development','results/paired_local_development.json')
  registry['generation'].update(status='rejected_development',accepted='P0',evidence='results/paired_local_development.json')
  return
 if not run('local_hist',['paired_local_eval.py','historical'],HERE/'results/paired_local_historical.json',7200):return
 if not gate(read(HERE/'results/paired_local_historical.json')):
  iteration('paired_local_v3','rejected_regression','results/paired_local_historical.json');return
 if run('local_confirm',['paired_local_eval.py','confirmation_C'],HERE/'results/paired_local_confirmation_C.json',14400):
  accept=gate(read(HERE/'results/paired_local_confirmation_C.json'))
  iteration('paired_local_v3','accepted_scoped' if accept else 'rejected','results/paired_local_confirmation_C.json')
  registry['generation'].update(status='accepted_scoped' if accept else 'rejected',accepted=str(STORE/'paired_local_delta.pt') if accept else 'P0')

def run_contrast(run,iteration,registry):
 stages=[('pair_dev_extract',['paired_local.py','extract','--split','development'],STORE/'paired_local_development.npz'),
  ('pair_diag_train',['paired_diagnostic.py','train'],HERE/'results/paired_diagnostic_train.json'),
  ('pair_diag_dev',['paired_diagnostic.py','development'],HERE/'results/paired_diagnostic_development.json'),
  ('pair_gradient',['paired_gradient.py'],HERE/'results/paired_gradient.json'),
  ('contrast_fit',['contrast_fit.py'],STORE/'contrast_fit.json'),
  ('contrast_diag_dev',['contrast_diagnostic.py','development'],HERE/'results/contrast_diagnostic_development.json'),
  ('contrast_diag_train',['contrast_diagnostic.py','train'],HERE/'results/contrast_diagnostic_train.json')]
 if not all(run(*s) for s in stages):return
 p=read(HERE/'results/contrast_diagnostic_development.json')['paired']['49']
 if p['mse']['ci95'][1]<0 and p['gain']['ci95'][0]>0:
  if run('contrast_native',['contrast_eval.py','development'],HERE/'results/contrast_development.json',7200):
   v=read(HERE/'results/contrast_development.json');q=v['paired'];m=v['movement_margin']
   good=(q['timing_response']['n']>=12 and q['timing_response']['ci95'][0]>0 and
    q['event_error_s']['ci95'][1]<0 and q['stick_cm_s']['ci95'][1]<=5 and
    q['penetration_max_m']['ci95'][1]<=.01 and q['text_cosine']['ci95'][0]>=-.02 and all(x['mean']>=0 for x in m.values()))
   if not good:iteration('contrast_adapter_v4','rejected_development','results/contrast_development.json')
   else:
    if not run('contrast_hist',['contrast_eval.py','historical'],HERE/'results/contrast_historical.json',7200):return
    h=read(HERE/'results/contrast_historical.json');q=h['paired'];m=h['movement_margin']
    if not (q['timing_response']['n']>=12 and q['timing_response']['ci95'][0]>0 and
     q['event_error_s']['ci95'][1]<0 and q['stick_cm_s']['ci95'][1]<=5 and q['penetration_max_m']['ci95'][1]<=.01 and
     q['text_cosine']['ci95'][0]>=-.02 and all(x['mean']>=0 for x in m.values())):
     iteration('contrast_adapter_v4','rejected_regression','results/contrast_historical.json');return
    if run('contrast_confirm',['contrast_eval.py','confirmation_C'],HERE/'results/contrast_confirmation_C.json',14400):
     h=read(HERE/'results/contrast_confirmation_C.json');q=h['paired'];m=h['movement_margin']
     accept=(q['timing_response']['n']>=12 and q['timing_response']['ci95'][0]>0 and
      q['event_error_s']['ci95'][1]<0 and q['stick_cm_s']['ci95'][1]<=5 and q['penetration_max_m']['ci95'][1]<=.01 and
      q['text_cosine']['ci95'][0]>=-.02 and all(x['mean']>=0 for x in m.values()))
     iteration('contrast_adapter_v4','accepted_scoped' if accept else 'rejected','results/contrast_confirmation_C.json')
     registry['generation'].update(status='accepted_scoped' if accept else 'rejected',
       accepted=str(STORE/'contrast_delta.pt') if accept else 'P0')
    return
 else:
  iteration('contrast_adapter_v4','rejected_development','results/contrast_diagnostic_development.json')
  registry['generation'].update(status='rejected_development',accepted='P0',evidence='results/contrast_diagnostic_development.json')
 run('contrast_positive',['contrast_positive_control.py'],HERE/'results/contrast_positive_control.json',7200)

def run_shared(run,iteration,registry):
 stages=[('shared_fit',['shared_noise_fit.py'],STORE/'shared_noise_fit.json'),
  ('shared_diag_dev',['shared_noise_diagnostic.py','development'],HERE/'results/shared_noise_diagnostic_development.json'),
  ('shared_diag_train',['shared_noise_diagnostic.py','train'],HERE/'results/shared_noise_diagnostic_train.json')]
 if not all(run(*s) for s in stages):return
 p=read(HERE/'results/shared_noise_diagnostic_development.json')['paired']['49']
 if not (p['mse']['ci95'][1]<0 and p['gain']['ci95'][0]>0):
  iteration('shared_noise_adapter_v5','rejected_development','results/shared_noise_diagnostic_development.json')
  registry['generation'].update(status='rejected_development',accepted='P0');return
 if not run('shared_native',['shared_noise_eval.py','development'],HERE/'results/shared_noise_development.json',7200):return
 def gate(v):
  p=v['paired'];m=v['movement_margin']
  return (p['timing_response']['n']>=12 and p['timing_response']['ci95'][0]>0 and
   p['event_error_s']['ci95'][1]<0 and p['stick_cm_s']['ci95'][1]<=5 and
   p['penetration_max_m']['ci95'][1]<=.01 and p['text_cosine']['ci95'][0]>=-.02 and
   all(x['mean']>=0 for x in m.values()))
 if not gate(read(HERE/'results/shared_noise_development.json')):
  iteration('shared_noise_adapter_v5','rejected_development','results/shared_noise_development.json')
  registry['generation'].update(status='rejected_development',accepted='P0',evidence='results/shared_noise_development.json');return
 if not run('shared_hist',['shared_noise_eval.py','historical'],HERE/'results/shared_noise_historical.json',7200):return
 if not gate(read(HERE/'results/shared_noise_historical.json')):
  iteration('shared_noise_adapter_v5','rejected_regression','results/shared_noise_historical.json');return
 if run('shared_confirm',['shared_noise_eval.py','confirmation_C'],HERE/'results/shared_noise_confirmation_C.json',14400):
  accepted=gate(read(HERE/'results/shared_noise_confirmation_C.json'))
  iteration('shared_noise_adapter_v5','accepted_scoped' if accepted else 'rejected','results/shared_noise_confirmation_C.json')
  registry['generation'].update(status='accepted_scoped' if accepted else 'rejected',
    accepted=str(STORE/'shared_noise_delta.pt') if accepted else 'P0')
