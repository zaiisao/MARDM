#!/usr/bin/env python3
"""Paired source summaries for frozen Stage 4 trajectory-likelihood arms."""
import csv,sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
SERVER=Path('/disk2/janine/frozen_trajectory_likelihood/stage4')
ARMS=('A0','A1','B0','B1','C0','C1','D0','D1')
METRICS=('target_stick_support_speed_rms_m_s','target_stick_drift_m','target_stick_clean_velocity_error_m_s','world_pos_rmse_all','world_vel_rmse_h_all','root_vel_rmse_h_all','root_traj_rmse_h','root_relative_joint_vel_rmse_h','target_root_velocity_rmse_h_m_s','target_relative_foot_velocity_rmse_m_s','target_world_support_velocity_rmse_m_s','root_path_change_m','target_stick_jitter_m_s2','slide_support_speed_m_s','air_foot_speed_m_s','outside_interval_max_excursion_m','penetration_m','bone_length_rmse_mm')
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 if rows:
  with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def boot(x,seed):
 v=np.asarray(x,float);v=v[np.isfinite(v)]
 if not len(v):return (np.nan,np.nan,np.nan)
 z=np.random.default_rng(seed).choice(v,(20000,len(v)),replace=True).mean(1)
 return float(v.mean()),float(np.quantile(z,.025)),float(np.quantile(z,.975))
def source_values(rows,arm,kind,metric,step=100):
 d={}
 for r in rows:
  if r['arm']==arm and r['kind']==kind and int(r['step'])==step:
   try:v=float(r[metric])
   except (TypeError,ValueError):continue
   if np.isfinite(v):d.setdefault(r['source'],[]).append(v)
 return {k:float(np.mean(v)) for k,v in d.items()}
def main():
 rows=[]
 for panel in ('archived','diagnostic'):rows+=read(SERVER/f'stage4_{panel}_trajectory.csv')
 contrasts=[]
 pairs=[('A1','A0'),('B1','B0'),('C1','C0'),('D1','D0'),('B0','A0'),('C0','A0'),('D0','A0'),('B1','A1'),('C1','A1'),('D1','A1'),('D1','B1')]
 for panel in ('archived','diagnostic'):
  sub=[r for r in rows if r['panel']==panel]
  for kind in ('clean','foot_drift','root_drift','foot_jitter','root_jitter'):
   for metric in METRICS:
    source={a:source_values(sub,a,kind,metric) for a in ARMS}
    for arm,barm in pairs:
     common=sorted(source[arm].keys()&source[barm].keys())
     delta=[source[arm][s]-source[barm][s] for s in common]
     m,lo,hi=boot(delta,1000+len(contrasts))
     contrasts.append(dict(panel=panel,kind=kind,metric=metric,contrast=f'{arm}-{barm}',sources=len(delta),mean_delta=m,median_delta=float(np.median(delta)) if delta else np.nan,CI_low=lo,CI_high=hi,improved=int(np.sum(np.asarray(delta)<0)),worsened=int(np.sum(np.asarray(delta)>0))))
   # Differences-in-differences for incremental physics in D vs latent-only A.
   for metric in METRICS:
    v={a:source_values(sub,a,kind,metric) for a in ARMS};common=sorted(set.intersection(*(set(v[a]) for a in ('A0','A1','D0','D1'))))
    delta=[(v['D1'][s]-v['D0'][s])-(v['A1'][s]-v['A0'][s]) for s in common];m,lo,hi=boot(delta,40000+len(contrasts))
    contrasts.append(dict(panel=panel,kind=kind,metric=metric,contrast='interaction_D_vs_A',sources=len(delta),mean_delta=m,median_delta=float(np.median(delta)) if delta else np.nan,CI_low=lo,CI_high=hi,improved=int(np.sum(np.asarray(delta)<0)),worsened=int(np.sum(np.asarray(delta)>0))))
 write(OUT/'stage4_trajectory_paired.csv',contrasts)
 # Source-paired trajectories at each recorded optimization checkpoint.
 trajectories=[]
 tmetrics=('target_stick_support_speed_rms_m_s','world_vel_rmse_h_all','root_traj_rmse_h',
           'root_relative_joint_vel_rmse_h','target_root_velocity_rmse_h_m_s',
           'target_relative_foot_velocity_rmse_m_s','outside_interval_max_excursion_m')
 for panel in ('archived','diagnostic'):
  sub=[r for r in rows if r['panel']==panel]
  for kind in ('clean','foot_drift','root_drift','foot_jitter','root_jitter'):
   for step in (0,1,2,5,10,20,40,60,80,100):
    for metric in tmetrics:
     values={a:source_values(sub,a,kind,metric,step) for a in ARMS}
     for arm,barm in pairs[:4]:
      common=sorted(values[arm].keys() & values[barm].keys())
      delta=[values[arm][s]-values[barm][s] for s in common]
      m,lo,hi=boot(delta,81000+len(trajectories))
      trajectories.append(dict(panel=panel,kind=kind,step=step,metric=metric,contrast=f'{arm}-{barm}',
       sources=len(delta),mean_delta=m,median_delta=float(np.median(delta)) if delta else np.nan,
       CI_low=lo,CI_high=hi,improved=int(np.sum(np.asarray(delta)<0)),worsened=int(np.sum(np.asarray(delta)>0))))
 write(OUT/'stage4_trajectory_curves.csv',trajectories)
 # These are one batch-reduced objective value repeated in each source row, not source observations.
 loss_rows={}
 for r in rows:
  key=(r['panel'],r['kind'],r['sign'],r['arm'],r['step'])
  loss_rows.setdefault(key,dict(panel=r['panel'],kind=r['kind'],sign=r['sign'],arm=r['arm'],step=r['step'],
   loss_physical_total=r['loss_physical_total'],loss_height=r['loss_height'],loss_pitch=r['loss_pitch'],
   loss_sticking=r['loss_sticking'],loss_penetration=r['loss_penetration']))
 write(OUT/'stage4_batch_loss_trajectory.csv',list(loss_rows.values()))
 # Small matched source subset sensitivity for position scale; compare the same first four sources at all sigmas.
 sens_paths={.002:Path('/disk2/janine/frozen_trajectory_likelihood/stage4_sensitivity_2mm/stage4_both_trajectory.csv'),
             .050:Path('/disk2/janine/frozen_trajectory_likelihood/stage4_sensitivity_50mm/stage4_both_trajectory.csv')}
 if all(p.exists() for p in sens_paths.values()):
  sens_data={sigma:read(path) for sigma,path in sens_paths.items()}
  sens_data[.010]=[]
  for panel in ('archived','diagnostic'):
   ids=list(dict.fromkeys(r['source'] for r in sens_data[.002] if r['panel']==panel))
   sens_data[.010].extend(r for r in rows if r['panel']==panel and r['source'] in ids)
  sens_rows=[]
  for sigma,sr in sens_data.items():
   for panel in ('archived','diagnostic'):
    sub=[r for r in sr if r['panel']==panel]
    for kind in ('foot_drift','root_drift','foot_jitter','root_jitter'):
     for metric in ('target_stick_support_speed_rms_m_s','world_vel_rmse_h_all','root_traj_rmse_h'):
      values={a:source_values(sub,a,kind,metric) for a in ARMS}
      for arm,barm in pairs[:4]:
       common=sorted(values[arm].keys()&values[barm].keys());delta=[values[arm][s]-values[barm][s] for s in common]
       m,lo,hi=boot(delta,92000+len(sens_rows))
       sens_rows.append(dict(panel=panel,sigma_pos_m=sigma,kind=kind,metric=metric,contrast=f'{arm}-{barm}',sources=len(delta),mean_delta=m,median_delta=float(np.median(delta)) if delta else np.nan,CI_low=lo,CI_high=hi))
  write(OUT/'stage4_position_scale_sensitivity.csv',sens_rows)
 # Match physical improvement by interpolating each source/sign trajectory; both signs must reach each target.
 matched=[]
 for panel in ('archived','diagnostic'):
  sub=[r for r in rows if r['panel']==panel]
  for kind in ('foot_drift','root_drift','foot_jitter','root_jitter'):
   for arm in ARMS:
    keys=sorted({(r['source'],r['sign']) for r in sub if r['arm']==arm and r['kind']==kind},key=lambda q:(q[0],int(q[1])))
    trajectories={}
    for key in keys:
     q=sorted([r for r in sub if r['arm']==arm and r['kind']==kind and (r['source'],r['sign'])==key],key=lambda r:int(r['step']))
     initial=float(q[0]['target_stick_support_speed_rms_m_s']);trajectories[key]=(q,initial)
    for target in (.10,.25,.50):
     per={}
     for (source,sign),(q,initial) in trajectories.items():
      if initial<=1e-8:continue
      threshold=initial*(1-target);hit=None
      for left,right in zip(q[:-1],q[1:]):
       y0=float(left['target_stick_support_speed_rms_m_s']);y1=float(right['target_stick_support_speed_rms_m_s'])
       if y0>threshold and y1<=threshold:
        frac=(y0-threshold)/(y0-y1) if y0!=y1 else 0.
        hit={k:float(left[k])+(float(right[k])-float(left[k]))*frac for k in METRICS if left.get(k) not in ('','nan') and right.get(k) not in ('','nan')}
        hit['step']=float(left['step'])+(float(right['step'])-float(left['step']))*frac;break
      if hit is not None:per.setdefault(source,{})[sign]=hit
     reached=[s for s,v in per.items() if len(v)==2]
     total=len({s for s,_ in keys});
     for metric in ('target_stick_support_speed_rms_m_s','world_vel_rmse_h_all','root_traj_rmse_h','root_relative_joint_vel_rmse_h','target_root_velocity_rmse_h_m_s','target_relative_foot_velocity_rmse_m_s','outside_interval_max_excursion_m','root_path_change_m'):
      vals=[np.mean([per[s][sg][metric] for sg in per[s]]) for s in reached if all(metric in per[s][sg] for sg in per[s])]
      m,lo,hi=boot(vals,71000+len(matched));matched.append(dict(panel=panel,kind=kind,arm=arm,target_reduction=target,metric=metric,total_sources=total,reached_both_signs=len(reached),fraction_reached_both_signs=len(reached)/total if total else 0,sources=len(vals),mean=m,median=float(np.median(vals)) if vals else np.nan,CI_low=lo,CI_high=hi))
 write(OUT/'stage4_trajectory_matched_correction.csv',matched)
 # Cross-arm correction-strength comparison: same sources and both signs must reach each target in all physics arms.
 common_rows=[]
 for panel in ('archived','diagnostic'):
  sub=[r for r in rows if r['panel']==panel]
  for kind in ('foot_drift','root_drift','foot_jitter','root_jitter'):
   for target in (.10,.25,.50):
    achieved={}
    for arm in ('A1','B1','C1','D1'):
     series={}
     keys={(r['source'],r['sign']) for r in sub if r['arm']==arm and r['kind']==kind}
     for source,sign in keys:
      q=sorted([r for r in sub if r['arm']==arm and r['kind']==kind and r['source']==source and r['sign']==sign],key=lambda r:int(r['step']))
      if not q:continue
      init=float(q[0]['target_stick_support_speed_rms_m_s']);threshold=init*(1-target);hit=None
      if init>1e-8:
       for left,right in zip(q[:-1],q[1:]):
        y0=float(left['target_stick_support_speed_rms_m_s']);y1=float(right['target_stick_support_speed_rms_m_s'])
        if y0>threshold and y1<=threshold:
         f=(y0-threshold)/(y0-y1) if y0!=y1 else 0.
         hit={m:float(left[m])+(float(right[m])-float(left[m]))*f for m in METRICS if left.get(m) not in ('','nan') and right.get(m) not in ('','nan')};break
      if hit is not None:series.setdefault(source,{})[sign]=hit
     achieved[arm]={s:v for s,v in series.items() if len(v)==2}
    common=set.intersection(*(set(achieved[a]) for a in ('A1','B1','C1','D1')))
    for metric in ('target_stick_support_speed_rms_m_s','world_vel_rmse_h_all','root_traj_rmse_h','root_relative_joint_vel_rmse_h','target_root_velocity_rmse_h_m_s','target_relative_foot_velocity_rmse_m_s','outside_interval_max_excursion_m'):
     vals={arm:{s:np.mean([achieved[arm][s][sg][metric] for sg in achieved[arm][s]]) for s in common if all(metric in achieved[arm][s][sg] for sg in achieved[arm][s])} for arm in ('A1','B1','C1','D1')}
     for arm,barm in (('B1','A1'),('C1','A1'),('D1','A1'),('D1','B1')):
      paired=[vals[arm][s]-vals[barm][s] for s in common if s in vals[arm] and s in vals[barm]]
      m,lo,hi=boot(paired,91000+len(common_rows))
      common_rows.append(dict(panel=panel,kind=kind,target_reduction=target,metric=metric,contrast=f'{arm}-{barm}',
       common_sources=len(paired),all_arm_common_sources=len(common),mean_delta=m,median_delta=float(np.median(paired)) if paired else np.nan,
       CI_low=lo,CI_high=hi,improved=int(np.sum(np.asarray(paired)<0)),worsened=int(np.sum(np.asarray(paired)>0))))
 write(OUT/'stage4_trajectory_matched_common.csv',common_rows)
 # Plot physical improvement vs fidelity cost against A0, averaging signs within source.
 pdat=[]
 for panel in ('archived','diagnostic'):
  sub=[r for r in rows if r['panel']==panel]
  for kind in ('foot_drift','root_drift','foot_jitter','root_jitter'):
   base={m:source_values(sub,'A0',kind,m) for m in ('target_stick_support_speed_rms_m_s','world_vel_rmse_h_all')}
   for arm in ARMS:
    x=source_values(sub,arm,kind,'target_stick_support_speed_rms_m_s');y=source_values(sub,arm,kind,'world_vel_rmse_h_all')
    for sid in sorted(x.keys()&y.keys()&base['target_stick_support_speed_rms_m_s'].keys()&base['world_vel_rmse_h_all'].keys()):
     pdat.append((panel,kind,arm,base['target_stick_support_speed_rms_m_s'][sid]-x[sid],y[sid]-base['world_vel_rmse_h_all'][sid]))
 fig,ax=plt.subplots(figsize=(8,6));colors=dict(A0='#777777',A1='#222222',B0='#4477aa',B1='#224466',C0='#cc6677',C1='#883344',D0='#66aa55',D1='#336633')
 for arm in ARMS:
  q=[v for v in pdat if v[2]==arm];ax.scatter([v[3]*1000 for v in q],[v[4]*1000 for v in q],s=15,alpha=.45,color=colors[arm],label=arm)
 ax.axhline(0,color='.6');ax.axvline(0,color='.6');ax.set(xlabel='A0 STICK RMS − arm STICK RMS (mm/s; positive is better)',ylabel='Arm − A0 whole-body horizontal velocity RMSE (mm/s; positive is cost)',title='Frozen AE: contact correction vs whole-body fidelity cost');ax.legend(ncol=4);fig.tight_layout();fig.savefig(OUT/'stage4_sticking_vs_fidelity.png',dpi=170);plt.close(fig)
 # Root and relative-foot error deltas against A0.
 fig,ax=plt.subplots(figsize=(8,6))
 for arm in ARMS:
  q=[]
  for panel in ('archived','diagnostic'):
   sub=[r for r in rows if r['panel']==panel]
   for kind in ('foot_drift','root_drift','foot_jitter','root_jitter'):
    root0=source_values(sub,'A0',kind,'target_root_velocity_rmse_h_m_s');root=source_values(sub,arm,kind,'target_root_velocity_rmse_h_m_s')
    rel0=source_values(sub,'A0',kind,'target_relative_foot_velocity_rmse_m_s');rel=source_values(sub,arm,kind,'target_relative_foot_velocity_rmse_m_s')
    for sid in root0.keys()&root.keys()&rel0.keys()&rel.keys():q.append((root[sid]-root0[sid],rel[sid]-rel0[sid]))
  if q:ax.scatter(np.array(q)[:,0]*1000,np.array(q)[:,1]*1000,s=16,alpha=.45,color=colors[arm],label=arm)
 ax.axhline(0,color='.6');ax.axvline(0,color='.6');ax.set(xlabel='Δ root velocity RMSE (mm/s; arm − A0)',ylabel='Δ target relative-foot velocity RMSE (mm/s; arm − A0)',title='Root vs relative-foot error attribution');ax.legend(ncol=4);fig.tight_layout();fig.savefig(OUT/'stage4_root_relative_tradeoff.png',dpi=170);plt.close(fig)
print('wrote paired contrasts, matched-correction summaries and plots; source-level bootstrap unit preserved')
if __name__=='__main__':main()
