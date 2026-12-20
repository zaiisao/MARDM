from common import *
def run_queues(run,iteration,registry):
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
 from sensor_queue import run_sensor
 run_sensor(run,iteration,registry)
