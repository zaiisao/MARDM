from common import *
def run_sensor(run,iteration,registry):
 stages=[('sensor_train',['sensor_calibration.py','extract','--split','train'],STORE/'sensor_train.npz'),
  ('sensor_fit',['sensor_calibration.py','fit'],STORE/'sensor_fit.json'),
  ('sensor_dev_extract',['sensor_calibration.py','extract','--split','development'],STORE/'sensor_development.npz'),
  ('sensor_dev',['sensor_calibration.py','evaluate','--split','development'],HERE/'results/sensor_development.json')]
 if not all(run(*s) for s in stages):
  registry['contact_posterior'].update(status='blocked',reason='Sensor calibration stage unavailable or budget exhausted.');return
 def gate(p):
  v=read(p)['paired']
  return v['log_loss']['ci95'][1]<0 and v['brier']['ci95'][1]<0 and v['f1']['ci95'][0]>=-.02
 if not gate(HERE/'results/sensor_development.json'):
  iteration('binary_temperature_v1','rejected_development','results/sensor_development.json')
  registry['contact_posterior'].update(status='rejected_development',evidence='results/sensor_development.json');return
 ok=run('sensor_confirm_extract',['sensor_calibration.py','extract','--split','confirmation'],STORE/'sensor_confirmation.npz')
 ok=ok and run('sensor_confirm',['sensor_calibration.py','evaluate','--split','confirmation'],HERE/'results/sensor_confirmation.json')
 if not ok:registry['contact_posterior'].update(status='blocked',reason='Confirmation incomplete');return
 accepted=gate(HERE/'results/sensor_confirmation.json')
 status='accepted_scoped' if accepted else 'rejected'
 iteration('binary_temperature_v1',status,'results/sensor_confirmation.json')
 registry['contact_posterior'].update(status=status,evidence='results/sensor_confirmation.json',
  accepted='binary loading calibration only' if accepted else 'P3 frozen')
