"""Resume the currently justified repair iteration and branch on frozen gates.

Run with the MARDM Python environment. Existing external jobs are observed
without terminating them. Only subprocesses launched here are subject to caps.
"""
from common import *
import argparse,subprocess,time,signal

STATE=HERE/'continuation_state.json'
P=HERE/'pipeline_state.json'
def complete(path):
 return path.exists() if isinstance(path,Path) else False
def cache_done(split,n):
 return len(list((STORE/f'event_commit_features_{split}').glob('*.pt')))==n
def process_running(script,args):
 target=script.name
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   a=p.read_bytes().decode().strip('\0').split('\0')
   if not a or not any(x in Path(a[0]).name for x in ('python','sh')):continue
   for i,v in enumerate(a):
    if Path(v).name==target and a[i+1:i+1+len(args)]==args:return True
  except (OSError,UnicodeError):pass
 return False
def main():
 p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--budget-hours',type=float,default=8)
 p.add_argument('--visible-gpu',default='1');p.add_argument('--status',action='store_true');a=p.parse_args()
 state=read(STATE) if a.resume and STATE.exists() else {}
 start=state.get('started',read(P)['started'])
 deadline=start+a.budget_hours*3600
 env=dict(os.environ,PYTHONPATH=str(ROOT),CUDA_VISIBLE_DEVICES=a.visible_gpu,REPAIR_DEVICE='cuda:0',
  OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
 state.update(started=start,deadline=deadline,goal_complete=False,status='active',stages=state.get('stages',{}))
 def save():
  state['remaining_seconds']=max(0,int(deadline-time.time()));state['updated']=time.time();dump(STATE,state)
 def run(name,script,args,done,cap=3600,gate=None):
  script=HERE/script
  if done():
   result='pass' if gate is None or gate() else 'fail'
   state['stages'][name]=dict(status=result,command=[script.name,*args],reused=True);save();return result
  if process_running(script,args):
   state['stages'][name]=dict(status='running_external',command=[script.name,*args]);save()
   if a.status:return 'running'
   until=min(deadline-1800,time.time()+cap)
   while time.time()<until and process_running(script,args) and not done():time.sleep(10)
   if done():return run(name,script.name,args,done,cap,gate)
   if process_running(script,args):
    state['stages'][name]['status']='external_wait_limit';save();return 'blocked'
  if a.status:return 'pending'
  left=deadline-time.time()-1800
  if left<=0:
   state['stages'][name]=dict(status='budget_blocked');save();return 'blocked'
  subprocess.run(['nvidia-smi','-L'],check=True,stdout=subprocess.DEVNULL)
  subprocess.run([sys.executable,'-c','import torch; assert torch.cuda.is_available()'],env=env,check=True)
  log=STORE/f'controller_{name}.log'
  state['stages'][name]=dict(status='running',command=[script.name,*args],log=str(log));save()
  with log.open('a') as f:
   command=(['sh',str(script),*args] if script.suffix=='.sh' else [sys.executable,'-u',str(script),*args])
   child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   try:code=child.wait(timeout=min(cap,left))
   except subprocess.TimeoutExpired:
    os.killpg(child.pid,signal.SIGTERM);child.wait();code=-1
  status=('pass' if gate is None or gate() else 'fail') if code==0 and done() else 'failed'
  state['stages'][name].update(status=status,exit_code=code);save();return status
 def file(name):return lambda:(HERE/'results'/name).exists()
 def gate(name):return lambda:read(HERE/'results'/name)['gate_pass']
 # Independent semantic and physical iterations may progress separately.
 event=run('decoded_event_native','decoded_event_native.py',['development'],file('decoded_event_native_development.json'),gate=gate('decoded_event_native_development.json'))
 if event=='pass':
  state['event_next']='Native event confirmation passed; test physical integration' if (HERE/'results/native_event_rollout_confirmation_J.json').exists() else 'Reserve fresh confirmation and validate before promotion'
 else:state['event_next']='Retain accepted event adapter; investigate measured native failure' if event=='fail' else 'Await native event screen'
 ok=True
 for split,n in [('train',32),('calibration',8),('development',6)]:
  status=run('event_cache_'+split,'event_commit_cache.py',[split],lambda s=split,k=n:cache_done(s,k))
  if status!='pass':ok=False;break
 if ok:
  fit=run('event_physical_fit','event_physical_fit.py',['fit','--steps','300'],
   lambda:(HERE/'results/event_physical_fit_train.json').exists())
  if fit=='pass':
   cal=run('event_physical_calibration','event_physical_fit.py',['calibrate'],file('event_physical_calibration.json'))
   if cal=='pass':
    screen=run('event_physical_screen','event_physical_fit.py',['evaluate'],file('event_physical_development.json'),gate=gate('event_physical_development.json'))
    if screen=='pass':
     dev=run('integrated_eventfit_development','integrated_native.py',['development','--candidate','eventfit'],
      file('integrated_native_eventfit_development.json'),gate=gate('integrated_native_eventfit_development.json'))
     if dev=='pass':
      run('integrated_eventfit_confirmation','integrated_native.py',['confirmation_E','--candidate','eventfit'],
       file('integrated_native_eventfit_confirmation_E.json'),gate=gate('integrated_native_eventfit_confirmation_E.json'))
 # The native-event candidate is independent of the rejected physical fits.
 ready=True
 for split,n in [('train',8),('calibration',4),('development',6)]:
  status=run('native_event_cache_'+split,'native_event_train_cache.py',[split],
   lambda s=split,k=n:len(list((STORE/f'native_event_fit_cache_{s}').glob('*.pt')))==k)
  if status!='pass':ready=False;break
 if ready:
  fit=run('native_event_fit','native_event_fit.py',['fit','--steps','300'],file('native_event_fit_train.json'))
  if fit=='pass':
   cal=run('native_event_calibration','native_event_fit.py',['calibrate'],file('native_event_calibration.json'))
   if cal=='pass':
    screen=run('native_event_offline','native_event_fit.py',['evaluate'],file('native_event_development.json'),gate=gate('native_event_development.json'))
    if screen=='pass':
     native=run('native_event_rollout_development','native_event_rollout.py',['development'],
      file('native_event_rollout_development.json'),gate=gate('native_event_rollout_development.json'))
     if native=='pass':
      run('native_event_rollout_confirmation','native_event_rollout.py',['confirmation_J'],
       file('native_event_rollout_confirmation_J.json'),gate=gate('native_event_rollout_confirmation_J.json'))
 native_result=HERE/'results/native_event_rollout_confirmation_J.json'
 if native_result.exists() and read(native_result)['gate_pass']:
  combined=run('native_event_physical_combined_development','native_event_physical_combined.py',['development'],
   file('native_event_physical_combined_development.json'),gate=gate('native_event_physical_combined_development.json'))
  if combined=='pass':
   run('native_event_physical_combined_confirmation','native_event_physical_combined.py',['confirmation_L'],
    file('native_event_physical_combined_confirmation_L.json'),gate=gate('native_event_physical_combined_confirmation_L.json'))
  elif combined=='fail':
   fit=run('native_event_physical_fit','native_event_physical_fit.py',['fit','--steps','300'],file('native_event_physical_fit_train.json'))
   if fit=='pass':
    cal=run('native_event_physical_calibration','native_event_physical_fit.py',['calibrate'],file('native_event_physical_calibration.json'))
    if cal=='pass':
     screen=run('native_event_physical_screen','native_event_physical_fit.py',['evaluate'],
      file('native_event_physical_development.json'),gate=gate('native_event_physical_development.json'))
     if screen=='pass':
      dev=run('native_event_physical_terminal_development','native_event_physical_terminal.py',['development'],
       file('native_event_physical_terminal_development.json'),gate=gate('native_event_physical_terminal_development.json'))
      if dev=='pass':
       run('native_event_physical_terminal_confirmation','native_event_physical_terminal.py',['confirmation_L'],
        file('native_event_physical_terminal_confirmation_L.json'),gate=gate('native_event_physical_terminal_confirmation_L.json'))
  terminal=HERE/'results/native_event_physical_terminal_confirmation_L.json'
  if terminal.exists() and read(terminal)['gate_pass']:
   run('native_physical_text_confirmation_M','native_physical_text.py',[],
    file('native_physical_text_M.json'),gate=gate('native_physical_text_M.json'))
 # Corrected cache contract. Historical double-correction results remain archived.
 run('geometry_canonical','geometry_canonical.py',[],file('geometry_canonical.json'),gate=gate('geometry_canonical.json'))
 run('geometry_p3_gradient_paths','geometry_p3_gradient_paths.py',[],file('geometry_p3_gradient_paths.json'))
 run('native_absolute_event_fit_v2','native_absolute_event_fit.py',['fit','--steps','250'],file('native_absolute_event_fit_v2.json'))
 run('native_absolute_event_development_v2','native_absolute_event_fit.py',['development'],file('native_absolute_event_development_v2.json'),gate=gate('native_absolute_event_development_v2.json'))
 run('native_absolute_event_calibration_v2','native_absolute_event_calibrate.py',[],file('native_absolute_event_calibration_v2.json'))
 run('native_event_error_breakdown_v2','native_event_error_breakdown.py',[],file('native_event_error_breakdown_v2.json'))
 run('native_joint_event_ladder_n4_v2','native_joint_event_ladder.py',['--sources','4'],file('native_joint_event_ladder_n4_v2.json'))
 ladder=run('native_joint_event_ladder_n32_v2','native_joint_event_ladder.py',['--sources','32'],file('native_joint_event_ladder_n32_v2.json'))
 if ladder=='pass':
  fit=run('native_oracle_distill_expanded_fit_v2','native_oracle_distill_expanded.py',['fit'],file('native_oracle_distill_expanded_fit_v2.json'))
  if fit=='pass':
   cal=run('native_oracle_distill_expanded_calibration_v2','native_oracle_distill_expanded.py',['calibration'],file('native_oracle_distill_expanded_calibration_v2.json'),gate=gate('native_oracle_distill_expanded_calibration_v2.json'))
   if cal=='pass':
    dev=run('native_oracle_distill_expanded_development_v2','native_oracle_distill_expanded.py',['development'],file('native_oracle_distill_expanded_development_v2.json'),gate=gate('native_oracle_distill_expanded_development_v2.json'))
    if dev=='pass':
     native=run('native_oracle_distill_native_development_v2','native_oracle_distill_native.py',['development'],file('native_oracle_distill_native_development_v2.json'),gate=gate('native_oracle_distill_native_development_v2.json'))
     if native=='pass':
      run('native_oracle_distill_native_confirmation_P_v2','native_oracle_distill_native.py',['confirmation_P'],file('native_oracle_distill_native_confirmation_P_v2.json'),gate=gate('native_oracle_distill_native_confirmation_P_v2.json'))
 task=run('native_oracle_task_fit','native_oracle_task_fit.py',['fit'],file('native_oracle_task_fit.json'))
 if task=='pass':
  cal=run('native_oracle_task_calibration','native_oracle_task_fit.py',['calibration'],file('native_oracle_task_calibration.json'),gate=gate('native_oracle_task_calibration.json'))
  if cal=='pass':
   dev=run('native_oracle_task_development','native_oracle_task_fit.py',['development'],file('native_oracle_task_development.json'),gate=gate('native_oracle_task_development.json'))
 scale_result=HERE/'results/native_oracle_scale_calibration.json'
 scale_script=HERE/'native_oracle_scale.py'
 active=any(process_running(scale_script,[stage]) for stage in ('cache','prepare','oracle','fit','calibration','development'))
 if active and not scale_result.exists():
  state['stages']['native_oracle_scale']=dict(status='running_external',command=['sh','run_native_oracle_scale.sh']);save()
 else:
  scale=run('native_oracle_scale','run_native_oracle_scale.sh',[],file('native_oracle_scale_calibration.json'),cap=5400,
   gate=gate('native_oracle_scale_calibration.json'))
  if scale=='pass':
   run('native_oracle_scale_development','native_oracle_scale.py',['development'],file('native_oracle_scale_development.json'),
    gate=gate('native_oracle_scale_development.json'))
 # Native-head regression and its decoded physical fit remain separate candidates.
 headscript=HERE/'native_head_capture.py'
 headactive=any(process_running(headscript,[split]) for split in ('train','calibration','development'))
 if headactive:
  state['stages']['native_head']=dict(status='running_external',command=['sh','run_native_head.sh']);save()
 else:
  run('native_head','run_native_head.sh',[],file('native_head_calibration.json'),cap=5400,
   gate=gate('native_head_calibration.json'))
 physical=run('native_head_physical_fit','native_head_physical_fit.py',['fit'],file('native_head_physical_fit.json'))
 if physical=='pass':
  run('native_head_physical_calibration','native_head_physical_fit.py',['calibration'],
   file('native_head_physical_calibration.json'),gate=gate('native_head_physical_calibration.json'))
 def expanded_done():
  for name in ('native_structured_expanded_calibration.json','native_structured_expanded_development.json',
               'native_structured_native_development.json','native_structured_native_confirmation_P.json',
               'native_structured_caption_Q.json'):
   path=HERE/'results'/name
   if not path.exists():return False
   if not read(path)['gate_pass']:return True
  return True
 def expanded_pass():
  path=HERE/'results/native_structured_caption_Q.json'
  return path.exists() and read(path)['gate_pass']
 expanding=any(process_running(HERE/'native_head_expand.py',['--shard',str(i)]) for i in (0,1))
 if expanding:
  state['stages']['native_structured_expanded']=dict(status='running_external',command=['sh','run_native_structured_expanded.sh']);save()
 else:
  run('native_structured_expanded','run_native_structured_expanded.sh',[],expanded_done,cap=5400,gate=expanded_pass)
 for split in ('calibration','development'):
  run('structured_root_'+split,'native_structured_root_contract.py',[split],
   file('native_structured_root_contract_'+split+'.json'))
 bone_cal=run('structured_bone_calibration','native_structured_bone_contract.py',['calibration'],
  file('native_structured_bone_contract_calibration.json'),gate=gate('native_structured_bone_contract_calibration.json'))
 if bone_cal=='pass':
  bone_dev=run('structured_bone_development','native_structured_bone_contract.py',['development'],
   file('native_structured_bone_contract_development.json'),gate=gate('native_structured_bone_contract_development.json'))
  if bone_dev=='pass':
   native=run('structured_bone_native_development','native_structured_bone_native.py',['development'],
    file('native_structured_bone_native_development.json'),gate=gate('native_structured_bone_native_development.json'))
   if native=='pass':
    conf=run('structured_bone_native_confirmation','native_structured_bone_native.py',['confirmation_P'],
     file('native_structured_bone_native_confirmation_P.json'),gate=gate('native_structured_bone_native_confirmation_P.json'))
    if conf=='pass':
     caption=run('structured_bone_caption','native_structured_bone_caption.py',[],
      file('native_structured_bone_caption_Q.json'),gate=gate('native_structured_bone_caption_Q.json'))
     if caption=='pass':
      run('structured_bone_text_prior','native_structured_bone_text.py',[],
       file('native_structured_bone_text_R.json'),gate=gate('native_structured_bone_text_R.json'))
 postactive=any(process_running(HERE/'structured_posterior_cache.py',['--shard',str(i)]) for i in (0,1))
 postactive=postactive or process_running(HERE/'structured_posterior_fit.py',[])
 def posterior_done():
  for name in ('structured_posterior_native_development.json','structured_posterior_native_confirmation_S.json',
               'structured_posterior_native_prior_R.json'):
   path=HERE/'results'/name
   if not path.exists():return False
   if not read(path)['gate_pass']:return True
  return True
 def posterior_pass():
  path=HERE/'results/structured_posterior_native_prior_R.json'
  return path.exists() and read(path)['gate_pass']
 if postactive:
  state['stages']['structured_posterior']=dict(status='running_external',command=['sh','run_structured_posterior.sh']);save()
 else:
  run('structured_posterior','run_structured_posterior.sh',[],posterior_done,cap=5400,gate=posterior_pass)
 state['next_action']='Review scoped gates and feasibility ladder before selecting the next repair'
 save();print(json.dumps(state,indent=2),flush=True)
if __name__=='__main__':main()
