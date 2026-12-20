"""Resume the current repair iteration without duplicating or interrupting jobs.

This status controller records decisions from preregistered result files.
GPU launches remain explicit when the only devices host unrelated workloads.
"""
import argparse,json,subprocess,time
from common import HERE,read,dump
STATE=HERE/'continuation_state.json'
def active(script,split):
 lines=subprocess.check_output(['ps','-eo','args'],text=True).splitlines()
 return any((' -u ' in l and script+' '+split in l) for l in lines)
def idle_gpu():
 try:
  g=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  a=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader,nounits'],text=True)
  busy={v.strip() for v in a.splitlines() if v.strip()}
  for row in g.splitlines():
   idx,uid,mem,util=[v.strip() for v in row.split(',')]
   if uid not in busy and int(mem)<=1024 and int(util)<=5:return idx
 except (OSError,ValueError,subprocess.CalledProcessError):pass
 return None
def decide():
 s=read(STATE);s.update(status='active',goal_complete=False,idle_gpu=idle_gpu())
 for split,script,key in [('confirmation_C','event_plan_eval.py','event_native'),('confirmation_C','event_plan_feasible.py','event_feasible')]:
  name='event_plan_'+split if key=='event_native' else 'event_feasible_'+split
  path=HERE/f'results/{name}.json'
  s[key+'_status']='complete' if path.exists() else 'running' if active(script,split) else 'pending'
 for split in ('development','confirmation_D'):
  path=HERE/f'results/physical_native_{split}.json'
  key='physical_native_'+split
  s[key]=('pass' if read(path)['gate_pass'] else 'fail') if path.exists() else 'running' if active('physical_native.py',split) else 'pending'
 s['event_adapter']='accepted_scoped' if s['event_native_status']=='complete' and s['event_feasible_status']=='complete' and read(HERE/'results/event_feasible_confirmation_C.json')['gate_pass'] else 'pending'
 if s['physical_native_development']=='fail':s['next_action']='Diagnose native physical transfer failure'
 elif s['physical_native_development']=='pass' and s['physical_native_confirmation_D']=='pending':s['next_action']='Run fresh confirmation D with authorized GPU capacity'
 elif s['physical_native_confirmation_D']=='pass':s['next_action']='Run event and combined regression checks before scoped promotion'
 else:s['next_action']='Run native physical development screen with authorized GPU capacity'
 dump(STATE,s);return s
def main():
 p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--budget-hours',type=float,default=8)
 p.add_argument('--watch',action='store_true');a=p.parse_args()
 end=time.monotonic()+max(0,a.budget_hours)*3600
 while True:
  s=decide();print(json.dumps({k:s.get(k) for k in ('event_adapter','physical_native_development','physical_native_confirmation_D','idle_gpu','next_action')}),flush=True)
  if not a.watch or time.monotonic()>=end:break
  time.sleep(min(60,max(0,end-time.monotonic())))
if __name__=='__main__':main()
