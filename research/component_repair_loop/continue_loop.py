"""Resume the current repair iteration without duplicating active evaluations.

GPU work is launched only on a device with no compute processes, low memory
usage and low utilization. Existing jobs are never stopped or modified.
"""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from common import HERE,STORE,read,dump,sha
STATE=HERE/'continuation_state.json'
PY='/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python'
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
 s=read(STATE);s['status']='active';s['goal_complete']=False
 c=HERE/'results/event_plan_confirmation_C.json';f=HERE/'results/event_feasible_development.json'
 if c.exists():
  x=read(c);p=x['paired'];m=x['movement_margin']
  s['event_confirmation_gate']=bool(p['timing_response']['n']>=12 and p['timing_response']['ci95'][0]>0 and
    p['event_error_s']['ci95'][1]<0 and p['stick_cm_s']['ci95'][1]<=5 and
    p['penetration_max_m']['ci95'][1]<=.01 and p['text_cosine']['ci95'][0]>=-.02 and
    all(v['mean']>=0 for v in m.values()))
  s['event_feasible_status']='complete' if f.exists() else 'pending_idle_gpu'
 else:s['event_feasible_status']='waiting_for_confirmation'
 s['native_confirmation_status']='complete' if c.exists() else 'running' if active('event_plan_eval.py','confirmation_C') else 'interrupted'
 s['idle_gpu']=idle_gpu()
 dump(STATE,s);return s
def main():
 p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--budget-hours',type=float,default=8)
 p.add_argument('--run-cpu',action='store_true');p.add_argument('--watch',action='store_true');a=p.parse_args()
 end=time.monotonic()+max(0,a.budget_hours)*3600
 while True:
  s=decide()
  if a.run_cpu and not (HERE/'results/probability_contracts.json').exists():
   subprocess.run([PY,'-u',str(HERE/'probability_contracts.py')],cwd=HERE.parents[1],check=True)
   s=decide()
  print(json.dumps({k:s.get(k) for k in ('native_confirmation_status','event_confirmation_gate','event_feasible_status','idle_gpu')}),flush=True)
  if not a.watch or time.monotonic()>=end:break
  time.sleep(min(60,max(0,end-time.monotonic())))
if __name__=='__main__':main()
