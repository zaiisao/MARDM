"""Adaptive confirmation and finalization after the diagnostic generation grid."""
import argparse,datetime,json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
STORE=Path(os.environ.get('CV_STORE','/disk3/jaehoon/component_validation_pipeline_20261219'))
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');ap.add_argument('--budget-hours',type=float,default=4)
 a=ap.parse_args();end=time.monotonic()+a.budget_hours*3600
 statep=STORE/'followup_state.json'
 state=json.loads(statep.read_text()) if a.resume and statep.exists() else {'stages':{},'decisions':[]}
 env=dict(os.environ,PYTHONPATH=str(ROOT),CV_STORE=str(STORE))
 rel='research/component_validation_pipeline/'
 def run(name,args,marker,cap=3600,final=False):
  marker=Path(marker)
  if a.resume and marker.exists():
   state['stages'][name]={'status':'complete','reused':True,'marker':str(marker)};write(statep,state);return True
  left=end-time.monotonic()-(0 if final else 1800)
  if left<=0:
   state['stages'][name]={'status':'budget_blocked'};write(statep,state);return False
  log=STORE/'logs'/f'followup_{name}.log';log.parent.mkdir(exist_ok=True)
  state['stages'][name]={'status':'running','command':args,'log':str(log)};write(statep,state)
  print('RUN',name,flush=True)
  try:
   with log.open('w') as f:r=subprocess.run([sys.executable,'-u',*args],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=min(left,cap))
   status='complete' if r.returncode==0 and marker.exists() else 'failed'
  except subprocess.TimeoutExpired:status='timeout'
  state['stages'][name].update(status=status,marker=str(marker));write(statep,state);print(name,status,flush=True)
  return status=='complete'
 def decision(obs,reason,action):
  item=dict(observed=obs,alternatives=reason,action=action)
  if item not in state['decisions']:state['decisions'].append(item);write(statep,state)
 comp=json.loads((STORE/'components_summary_64.json').read_text())
 if comp['coverage95']['mean']<.8:
  decision('Prior coverage below 80%','Geometry mean/covariance mismatch or ground reference',
   'Compare matched geometry and ground-reference controls; synthetic recovery does not prove anatomy.')
  run('geometry',[rel+'diagnostics/geometry_controls.py'],STORE/'geometry_controls.json')
 teach=json.loads((HERE/'results'/'teacher_summary.json').read_text())
 if teach['J3_t49_mask1.0_shifted']['minus_correct']['mean']<teach['P0_t49_mask1.0_shifted']['minus_correct']['mean']:
  decision('J3 high-noise shifted-plan advantage below P0','Weak transmission or different denoiser response',
   'Trace adapter, transformer and decoded response with phase reversal and unilateral shifts.')
  run('conditioning',[rel+'diagnostics/conditioning_trace.py'],STORE/'signal.json')
 run('reverse_noise',[rel+'diagnostics/reverse_noise.py'],STORE/'reverse_noise.json')
 run('training_estimator',[rel+'diagnostics/training_estimator.py'],STORE/'training_estimator_complete.json')
 # Confirm only prespecified primary comparisons on all 64, including 40 new sources.
 decision('Diagnostic panel informs confirmation','Small-panel effects and CFG interactions may not replicate',
   'Evaluate 64-source matched correct, shifted and manual controls, reporting the 40 nonoverlapping sources separately.')
 for model in ('P0','J3','released'):
  modes=('correct',) if model=='released' else ('correct','shifted','manual')
  for mode in modes:
   for cfg in ((1,4.5) if mode=='correct' else (1,)):
    label=f'gen_64_{model}_{mode}_cfg{cfg:g}_d0'
    run(label,[rel+'diagnostics/generation.py','--n','64','--model',model,'--mode',mode,'--cfg',str(cfg)],STORE/label/'complete.json')
 run('reference_metrics',[rel+'diagnostics/reference_metrics.py'],STORE/'reference_metrics.json')
 run('semantics',[rel+'diagnostics/semantics.py'],STORE/'semantics_complete.json',cap=7200)
 run('plan_contracts',[rel+'diagnostics/plan_contracts.py'],HERE/'results'/'plan_contracts.json')
 run('videos',[rel+'diagnostics/videos.py'],STORE/'videos'/'complete.json')
 run('contrast_videos',[rel+'diagnostics/videos.py','--contrasts'],STORE/'videos_contrasts'/'complete.json')
 run('component_summary',[rel+'component_summary.py'],STORE/'component_summary_complete.json')
 run('estimator_summary',[rel+'estimator_summary.py'],STORE/'estimator_summary_complete.json')
 run('synthesis',[rel+'synthesize.py'],STORE/'synthesis_complete.json',cap=7200)
 # Discriminating follow-ups: independent loading labels, synthetic identifiability,
 # prior coherence, context/initialization/reverse controls and feasible plan execution.
 for name in ('geometry_identifiability','contact_identifiability','prior_coherence','contact_evidence'):
  run(name,[rel+'diagnostics/'+name+'.py'],STORE/(name+'_complete.json'),cap=3600)
 run('geometry_prior_controls',[rel+'diagnostics/geometry_prior_controls.py'],STORE/'geometry_prior_controls_complete.json')
 run('sensor_transfer',[rel+'diagnostics/sensor_contact_transfer.py'],STORE/'sensor_contact_transfer_complete.json',cap=3600)
 for panel in ('diagnostic','new40'):
  for model in ('P0','J3'):
   run(f'factorial_{panel}_{model}',[rel+'diagnostics/context_reverse_factorial.py','--model',model,'--panel',panel],
    STORE/f'factorial_{panel}_{model}'/'complete.json',cap=7200)
   run(f'feasible_{panel}_{model}',[rel+'diagnostics/feasible_plan_execution.py','--model',model,'--panel',panel],
    STORE/f'feasible_execution_{panel}_{model}'/'complete.json',cap=7200)
 run('contact_normalization',[rel+'contact_normalization.py'],STORE/'contact_normalization_complete.json')
 run('trace_screens',[rel+'trace_screens.py'],STORE/'trace_screens_complete.json')
 run('extended_summary',[rel+'extended_summary.py'],STORE/'extended_summary_complete.json')
 run('extended_plots',[rel+'plot_extended.py'],STORE/'extended_plots_complete.json')
 run('report',[rel+'report.py'],STORE/'report_v2_complete.json',final=True)
 write(statep,state)
 write(HERE/'followup_state.json',state)
 if any(v['status']!='complete' for v in state['stages'].values()):
  raise SystemExit('Some stages remain blocked or failed; inspect followup_state.json and logs.')
if __name__=='__main__':main()
