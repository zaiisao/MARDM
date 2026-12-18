"""Summarize paired PIDM results with source-motion bootstrap intervals."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
METRICS={'stick_speed':('sticking_speed_cm_s','mean'),'stick_rms':('sticking_speed_cm_s','rms'),
 'root_speed':('root_mean_speed_m_s',),'root_travel':('root_path_length_m',),
 'local_speed':('root_relative_joint_velocity_rms_m_s',),'cancellation':('root_foot_cancellation',),
 'episode_displacement':('sticking_episode_net_displacement_cm','mean'),
 'drift':('low_frequency_foot_drift_cm_s',),'jitter':('high_frequency_foot_jitter_cm',),
 'height_rms_mm':('sticking_support_height_mm','rms'),'pitch_rms':('sticking_pitch_residual_rad','rms'),
 'physical_nll':('nll_per_valid_observation_nats','total')}
def get(r,path):
 for k in path:r=r[k]
 return r
def read(p):return [json.loads(s) for s in Path(p).open()]
def key(r):return (r['condition_mode'],r['source'],r['timestep'],r['CFG'])
def ci(x,rng):
 x=np.asarray(x,float);n=len(x)
 if not n:return None
 boot=x[rng.integers(0,n,size=(4000,n))].mean(1)
 return {'n_motions':n,'mean':float(x.mean()),'ci95':list(map(float,np.quantile(boot,[.025,.975])))}
def main():
 p=argparse.ArgumentParser();p.add_argument('--external',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 ext=Path(a.external);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 old=read(ROOT/'research/physical-likelihood-transfer/per_motion_results.jsonl');new=read(ext/'evaluation/per_motion_results.jsonl')
 all_old=old
 old=[r for r in old if r['generator_checkpoint']=='J3' and r['generator_weights']=='ema' and r['calibration']=='J3_common']
 groups={}
 for label,rows in [('old',old),('new',new)]:
  for r in rows:groups.setdefault(key(r),{}).setdefault(label,{}).setdefault(r['panel_index'],[]).append(r)
 rng=np.random.default_rng(20261218);summary={};cats={}
 for k,ds in groups.items():
  if not all(x in ds for x in ('old','new')):continue
  ids=sorted(set(ds['old'])&set(ds['new']));name='|'.join(map(str,k));summary[name]={};cats[name]={}
  for metric,path in METRICS.items():
   trip=[]
   for i in ids:
    aa=[get(r,path) for r in ds['old'][i]];bb=[get(r,path) for r in ds['new'][i]]
    aa=[v for v in aa if v is not None];bb=[v for v in bb if v is not None]
    if aa and bb:trip.append((i,float(np.mean(aa)),float(np.mean(bb))))
   if not trip:continue
   summary[name][metric]={'old':ci([v[1] for v in trip],rng),'new':ci([v[2] for v in trip],rng),
                          'old_minus_new':ci([v[1]-v[2] for v in trip],rng)}
   for cat in sorted({ds['new'][i][0]['category'] for i,_,_ in trip}):
    vals=[v for v in trip if ds['new'][v[0]][0]['category']==cat]
    cats[name].setdefault(cat,{})[metric]={'old':ci([v[1] for v in vals],rng),'new':ci([v[2] for v in vals],rng),
                                          'old_minus_new':ci([v[1]-v[2] for v in vals],rng)}
 context={}
 for r in all_old:
  if r['calibration']!='J3_common' or r['generator_weights'] not in ('ema','shared'):continue
  k='|'.join(map(str,(*key(r),r['generator_checkpoint'])))
  context.setdefault(k,{}).setdefault(r['panel_index'],[]).append(r)
 context_out={}
 for k,by in context.items():
  context_out[k]={}
  for metric,path in METRICS.items():
   vals=[]
   for rr in by.values():
    v=[get(r,path) for r in rr];v=[x for x in v if x is not None]
    if v:vals.append(float(np.mean(v)))
   context_out[k][metric]=ci(vals,rng)
 (out/'historical_context.json').write_text(json.dumps(context_out,indent=2)+'\n')
 (out/'paired_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 (out/'category_summary.json').write_text(json.dumps(cats,indent=2)+'\n')
 fig,axs=plt.subplots(2,2,figsize=(10,7))
 for ax,metric in zip(axs.flat,('stick_speed','root_speed','local_speed','cancellation')):
  for label in ('old','new'):
   ts=[];ys=[]
   for t in (0,4,9,19,29,39,49):
    k=f'teacher_conditioned|training_two_call_DDIM|{t}|None'
    if metric in summary.get(k,{}):ts.append(t);ys.append(summary[k][metric][label]['mean'])
   ax.plot(ts,ys,marker='o',label=label)
  ax.set(xlabel='Timestep',ylabel=metric);ax.grid(alpha=.2);ax.legend()
 fig.tight_layout();fig.savefig(out/'training_proxy.png',dpi=150);plt.close(fig)
 pooled=np.load(ext/'evaluation/pooled_observations.npz')
 pooled_summary=json.loads((ext/'evaluation/pooled_distributions.json').read_text())
 thresholds={}
 for name in pooled.files:
  if name.endswith('___stick_speed_m_s'):
   speed=pooled[name]*100
   thresholds[name.removesuffix('___stick_speed_m_s')]={'n':len(speed),
    'fraction_above_cm_s':{str(k):float(np.mean(speed>k)) if len(speed) else None for k in (2,5,10,20)}}
 (out/'speed_exceedance.json').write_text(json.dumps(thresholds,indent=2)+'\n')

 fig,axs=plt.subplots(1,2,figsize=(11,4))
 for t in (0,4,9,19,29,39,49):
  name=f'training_two_call_DDIM__teacher__{t}__None___stick_speed_m_s'
  if name in pooled:
   x=np.sort(pooled[name]*100);axs[0].plot(x,np.arange(1,len(x)+1)/len(x),label=str(t))
  item=pooled_summary.get(f'training_two_call_DDIM|teacher|{t}|None',{}).get('stick_speed_m_s',{})
  if item:
   axs[1].scatter(t,item['mean']*100,color='C0');axs[1].scatter(t,item['sd']*100,color='C1')
 axs[0].set(xlabel='Sticking speed (cm/s)',ylabel='Pooled ECDF');axs[0].legend(title='Timestep')
 axs[1].set(xlabel='Timestep',ylabel='Pooled sticking speed (cm/s)')
 axs[1].plot([],[],color='C0',label='Mean');axs[1].plot([],[],color='C1',label='SD');axs[1].legend()
 fig.tight_layout();fig.savefig(out/'sticking_distributions.png',dpi=150);plt.close(fig)
 cal=json.loads((ext/'calibration.json').read_text());coef=cal['applied_coefficient']
 checks=[]
 for r in cal['records']:
  if r['phase']!='direct_verification':continue
  ref=next(v for v in cal['records'] if v['phase']=='calibration' and v['batch']==r['batch'] and v['timestep']==r['timestep'])
  checks.append({'batch':r['batch'],'timestep':r['timestep'],'predicted_ratio':ref['ratio']*coef,
                 'direct_ratio':r['ratio'],'relative_error':abs(r['ratio']-ref['ratio']*coef)/max(abs(r['ratio']),1e-20)})
 from diffusions.diffusion import create_diffusion
 d=create_diffusion(timestep_respacing='',noise_schedule='cosine',use_kl=False,predict_xstart=True)
 scales=json.loads((ROOT/'research/physical-likelihood-transfer/calibration_parameters.json').read_text())['P0_native_from_fitted_P3']
 schedule=[{'timestep':k,'sigma_k_squared':float(np.exp(d.posterior_log_variance_clipped[k])),
            'effective_sd_multiplier':float(np.sqrt(np.exp(d.posterior_log_variance_clipped[k])/coef)),
            'effective_sd':{n:float(v*np.sqrt(np.exp(d.posterior_log_variance_clipped[k])/coef))
                 for n,v in scales.items() if n.endswith('_sd')}} for k in range(d.num_timesteps)]
 (out/'variance_schedule.json').write_text(json.dumps({'coefficient':coef,'schedule':schedule,'direct_gradient_checks':checks},indent=2)+'\n')
 fig,ax=plt.subplots()
 for step in (0,100,300,1000):
  f=ext/('calibration.json' if step==0 else f'gradient_step_{step}.json')
  if not f.exists():continue
  d0=json.loads(f.read_text());rr=[r for r in d0['records'] if r['phase']=='calibration']
  ts=sorted({r['timestep'] for r in rr});ys=[np.median([r['ratio']*coef for r in rr if r['timestep']==t]) for t in ts]
  ax.plot(ts,ys,marker='o',label=f'step {step}')
 ax.set(xlabel='Timestep',ylabel='Median calibrated B/A gradient ratio',yscale='log');ax.legend();ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(out/'gradient_ratios.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
