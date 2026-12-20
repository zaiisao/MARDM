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
