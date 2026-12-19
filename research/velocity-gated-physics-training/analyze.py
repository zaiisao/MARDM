"""Source-cluster paired bootstrap for the complete native-generation campaign."""
import argparse,json
from pathlib import Path
import numpy as np
from vg_common import OUT

METRICS=('stick_cm_s','grounded_stick_cm_s','grounded_speed_cm_s','episode_displacement_cm',
 'drift_cm_s','jitter_cm','air_height_m','air_clearance_rate','contact_height_abs_m',
 'pitch_error_rad','penetration_m','contact_timing_s','contact_height_agreement',
 'root_speed_m_s','root_travel_m','root_energy_m2_s2','swing_speed_m_s','slide_speed_m_s',
 'relative_support_speed_m_s','cancellation','whole_body_speed_m_s','amplitude_m',
 'clip_cosine','reference_mse','plan_agreement_advantage','plan_timing_advantage',
 'inferred_stick_cm_s','inferred_grounded_stick_cm_s','inferred_contact_height_agreement',
 *('prescribed_occupancy_'+str(k) for k in range(7)),
 *('inferred_occupancy_'+str(k) for k in range(7)))

def load(root):
 data={}
 for arm in ('P0','A','B','C','D'):
  files=list((root/arm).glob('*.jsonl'))
  for p in files:
   for line in p.read_text().splitlines():
    r=json.loads(line);key=(arm,r['weights'],r['cfg'],r['condition'],r['motion_id'].lstrip('M'))
    vals={**r['metrics'],'clip_cosine':r['clip_cosine'],'reference_mse':r['reference_mse']}
    inf=r.get('inferred',{})
    for k in ('stick_cm_s','grounded_stick_cm_s','contact_height_agreement'):vals['inferred_'+k]=inf.get(k)
    for k,v in enumerate(r['metrics']['occupancy']):vals['prescribed_occupancy_'+str(k)]=v
    for k,v in enumerate(inf.get('occupancy',[])):vals['inferred_occupancy_'+str(k)]=v
    alt=r.get('alternate')
    if alt:
     vals['plan_agreement_advantage']=r['metrics']['contact_height_agreement']-alt['contact_height_agreement']
     if r['metrics']['contact_timing_s'] is not None and alt['contact_timing_s'] is not None:
      vals['plan_timing_advantage']=alt['contact_timing_s']-r['metrics']['contact_timing_s']
    for k in METRICS:
     v=vals.get(k)
     if v is not None and np.isfinite(v):data.setdefault(key,{}).setdefault(k,[]).append(float(v))
 return {k:{m:float(np.mean(v)) for m,v in vals.items()} for k,vals in data.items()}

def interval(v,seed=20261220):
 a=np.array(v,dtype=float)
 if not len(a):return None
 rng=np.random.default_rng(seed)
 boot=a[rng.integers(len(a),size=(5000,len(a)))].mean(1)
 return dict(mean=float(a.mean()),ci95=[float(x) for x in np.quantile(boot,[.025,.975])],n=len(a))

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default=OUT+'/evaluation')
 p.add_argument('--out',default=OUT+'/statistics.json');a=p.parse_args()
 data=load(Path(a.root));groups={}
 for (arm,w,cfg,cond,source),vals in data.items():
  for m,v in vals.items():groups.setdefault((arm,w,cfg,cond,m),{})[source]=v
 means=[];contrasts=[]
 for key,vs in sorted(groups.items()):
  means.append(dict(zip(('arm','weights','cfg','condition','metric'),key),**interval(list(vs.values()))))
 for w in ('raw','ema'):
  for cfg in (1.,4.5):
   for cond in ('recorded','text','manual','manual_shifted'):
    for left,right in (('C','B'),('C','D'),('C','A'),('C','P0'),('B','A'),('D','A'),('A','P0')):
     for m in METRICS:
      l=groups.get((left,w,cfg,cond,m),{});r=groups.get((right,'ema' if right=='P0' else w,cfg,cond,m),{})
      ids=sorted(l.keys()&r.keys())
      if not ids:continue
      z=interval([l[i]-r[i] for i in ids]);base=float(np.mean([r[i] for i in ids]))
      contrasts.append(dict(left=left,right=right,weights=w,cfg=cfg,condition=cond,metric=m,
                            comparator_mean=base,relative_change=z['mean']/abs(base) if abs(base)>1e-8 else None,**z))
 interactions=[]
 for arm in ('P0','A','B','C','D'):
  for w in (('ema',) if arm=='P0' else ('raw','ema')):
   for cond in ('recorded','text','manual','manual_shifted'):
    for m in METRICS:
     l=groups.get((arm,w,4.5,cond,m),{});r=groups.get((arm,w,1.,cond,m),{})
     ids=sorted(l.keys()&r.keys())
     if ids:interactions.append(dict(arm=arm,weights=w,condition=cond,metric=m,
        **interval([l[i]-r[i] for i in ids])))
 Path(a.out).write_text(json.dumps(dict(means=means,paired=contrasts,cfg_effects=interactions,
  method='5000 paired source-motion bootstrap resamples after averaging two generation draws; conditional on one training seed'),
  indent=2,allow_nan=False)+'\n')
 print(len(data),'source-setting records',len(contrasts),'contrasts')
if __name__=='__main__':main()
