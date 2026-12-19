"""Sequential, resumable frozen-checkpoint validation. No optimizer is constructed."""
import argparse,datetime,json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
STORE=Path(os.environ.get('CV_STORE','/disk3/jaehoon/component_validation_pipeline_20261219'))
PYTHON=sys.executable
def write(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)
def main():
 p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--budget-hours',type=float,default=8)
 p.add_argument('--phase',choices=['all','generation','post'],default='all');a=p.parse_args()
 STORE.mkdir(parents=True,exist_ok=True);statefile=STORE/'pipeline_state.json'
 state=json.loads(statefile.read_text()) if a.resume and statefile.exists() else {'stages':{},'decisions':[]}
 end=time.monotonic()+a.budget_hours*3600
 env=dict(os.environ,PYTHONPATH=str(ROOT),CV_STORE=str(STORE))
 def run(name,cmd,marker,essential=True,seconds=None):
  marker=Path(marker);rec=state['stages']
  if a.resume and marker.exists():
   rec[name]={'status':'complete','marker':str(marker),'reused':True};write(statefile,state);return True
  left=end-time.monotonic()-(0 if name in ('report','followups') else 1800)
  if left<=0:
   rec[name]={'status':'budget_blocked'};write(statefile,state);return False
  limit=min(left,seconds or left);log=STORE/'logs'/f'{name}.log';log.parent.mkdir(exist_ok=True)
  rec[name]={'status':'running','command':cmd,'log':str(log),'started':datetime.datetime.now(datetime.timezone.utc).isoformat()};write(statefile,state)
  print('RUN',name,flush=True)
  try:
   with log.open('w') as f:r=subprocess.run([PYTHON,'-u',*cmd],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=limit)
   status='complete' if r.returncode==0 and marker.exists() else 'failed'
   rec[name].update(status=status,exit_code=r.returncode)
  except subprocess.TimeoutExpired:rec[name]['status']='timeout';status='timeout'
  write(statefile,state);print(name,status,flush=True);return status=='complete'
 rel='research/component_validation_pipeline/'
 if a.phase=='all':
  for n in (24,64):
   run(f'components{n}',[rel+'diagnostics/components.py',str(n)],STORE/f'components_summary_{n}.json',seconds=3600)
  run('fixtures',[rel+'diagnostics/fixtures.py'],STORE/'fixtures.json',seconds=1800)
  for n in (24,64):run(f'plans{n}',[rel+'plans.py',str(n)],STORE/f'ae_motion_{n}.npz',seconds=1800)
  run('teacher',[rel+'diagnostics/teacher.py'],STORE/'teacher_complete.json',seconds=3600)
 if a.phase in ('all','generation'):
  for cfg in (1,4.5):
   label=f'gen_24_released_correct_cfg{cfg:g}_d0'
   run(label,[rel+'diagnostics/generation.py','--model','released','--cfg',str(cfg)],STORE/label/'complete.json',seconds=1800)
  for mode in ('correct','shifted','manual','prior','shuffled','absent'):
   for cfg in (1,4.5):
    for model in ('P0','J3'):
     for draw in (0,1):
      label=f'gen_24_{model}_{mode}_cfg{cfg:g}_d{draw}'
      run(label,[rel+'diagnostics/generation.py','--model',model,'--mode',mode,'--cfg',str(cfg),'--draw',str(draw)],STORE/label/'complete.json',seconds=1800)
  for model in ('P0','J3'):
   for mode in ('correct','manual'):
    for cfg in (1,4.5):
     label=f'gen_24_{model}_{mode}_cfg{cfg:g}_d0_trace'
     run(label,[rel+'diagnostics/generation.py','--model',model,'--mode',mode,'--cfg',str(cfg),'--trace'],STORE/label/'complete.json',seconds=1800)
 if a.phase in ('all','post'):
  remaining=max(0,end-time.monotonic())
  run('followups',[rel+'followups.py','--resume','--budget-hours',str(remaining/3600)],
      STORE/'report_v2_complete.json',seconds=remaining)
 write(statefile,state)
 if (STORE/'report_v2_complete.json').exists():write(HERE/'pipeline_state.json',state)
 if any(v['status']!='complete' for v in state['stages'].values()):
  raise SystemExit('Some stages remain blocked or failed; inspect pipeline_state.json and logs.')
if __name__=='__main__':main()
