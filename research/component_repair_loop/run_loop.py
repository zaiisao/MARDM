"""Resumable, bounded repair controller. Decisions are based on frozen protocols."""
from common import *
import argparse,subprocess,time
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');ap.add_argument('--budget-hours',type=float,default=8)
 a=ap.parse_args();STORE.mkdir(parents=True,exist_ok=True)
 statep=STORE/'pipeline_state.json'
 state=read(statep) if a.resume and statep.exists() else dict(stages={},iterations=[],started=time.time())
 deadline=state["started"]+a.budget_hours*3600
 env=dict(os.environ,PYTHONPATH=str(ROOT),REPAIR_STORE=str(STORE))
 def persist():
  state['remaining_seconds']=max(0,int(deadline-time.time()))
  dump(statep,state);dump(HERE/'pipeline_state.json',state)
 def run(name,args,marker,cap=3600):
  if a.resume and marker.exists():
   state['stages'].setdefault(name,dict(status='reused',args=args,marker=str(marker)));persist();return True
  left=deadline-time.time()-1800
  if left<=0:state['stages'][name]={'status':'budget_blocked'};persist();return False
  state['stages'][name]=dict(status='running',args=args);persist()
  log=STORE/(name+'.log')
  try:
   with log.open('w') as f:r=subprocess.run([sys.executable,'-u',str(HERE/args[0]),*args[1:]],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=min(cap,left))
   ok=r.returncode==0 and marker.exists()
   status='complete' if ok else 'failed'
  except subprocess.TimeoutExpired:ok=False;status='timeout'
  state['stages'][name].update(status=status,log=str(log));persist();return ok
 def iteration(name,decision,evidence):
  item=dict(repair=name,decision=decision,evidence=evidence)
  if not any(x["repair"]==name for x in state["iterations"]):state['iterations'].append(item)
  persist()
  ledger=read(HERE/'repair_ledger.json') if (HERE/'repair_ledger.json').exists() else []
  if not any(x["repair"]==name for x in ledger):ledger.append(item)
  dump(HERE/'repair_ledger.json',ledger)
 def geo_gate(p):
  v=read(p)['paired']
  return (v['kl']['ci95'][1]<0 and v['coverage']['mean']>=.1 and v['coverage']['ci95'][0]>0
   and v['invalid']['ci95'][1]<=.01 and v['logz']['ci95'][0]>=-.1)
 stages=[('geo_train',['geometry.py','extract','--split','train'],STORE/'geometry_train.npz'),
  ('geo_fit',['geometry.py','fit'],STORE/'geometry_fit.json'),
  ('geo_dev_extract',['geometry.py','extract','--split','development'],STORE/'geometry_development.npz'),
  ('geo_dev',['geometry.py','development'],HERE/'results/geometry_development.json')]
 ok=all(run(*s) for s in stages)
 registry=read(HERE/'component_registry.json')
 if ok:
  dev=read(HERE/'results/geometry_development.json')['paired']
  if geo_gate(HERE/'results/geometry_development.json'):
   ok=run('geo_confirm_extract',['geometry.py','extract','--split','confirmation_A'],STORE/'geometry_confirmation_A.npz') and run(
    'geo_confirm',['geometry.py','confirmation_A'],HERE/'results/geometry_confirmation_A.json')
   if ok:
    accepted=geo_gate(HERE/'results/geometry_confirmation_A.json')
    decision='accepted_scoped' if accepted else 'rejected'
    iteration('geometry_mean_v1',decision,'results/geometry_confirmation_A.json')
    registry['geometry_prior'].update(status=decision,accepted=str(STORE/'geometry_mean_adapter.pt') if accepted else 'P3 original',
      evidence='results/geometry_confirmation_A.json',gate='G2 FAIL')
  else:
   iteration('geometry_mean_v1','rejected_development','results/geometry_development.json')
   registry['geometry_prior'].update(status='rejected_development')
 else:registry['geometry_prior'].update(status='blocked',reason='geometry stage failed or budget exhausted')
 dump(HERE/'component_registry.json',registry)
 # Additional queue handlers are registered in queue.py and evaluated independently.
 try:
  from queue_tasks import run_queues
  run_queues(run,iteration,registry)
 finally:
  dump(HERE/'component_registry.json',registry);persist()
 state['status']='completed_with_scoped_blockers' if not any(v['status'] in ('failed','timeout','budget_blocked','running') for v in state['stages'].values()) else 'partial'
 state['ended']=time.time()
 state['stop_reason']=('All justified bounded repairs screened. Independent anatomical and seven-state labels remain unavailable. No candidate passed native promotion.' if state['status']=='completed_with_scoped_blockers' else 'One or more stages failed or exhausted the budget. Inspect stage status and logs.')
 persist()
 print('Repair loop pass complete. See repair_ledger.json and component_registry.json',flush=True)
if __name__=='__main__':main()
