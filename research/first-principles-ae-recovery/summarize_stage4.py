#!/usr/bin/env python3
"""Source-level summaries and matched-reduction plots for the Stage 4 audit."""
import argparse,csv,pathlib
import numpy as np
import matplotlib.pyplot as plt

def load(p):
    with open(p,newline='') as f:return list(csv.DictReader(f))
def num(r,k):
    try:return float(r[k])
    except (KeyError,ValueError):return np.nan
def reduction(r,initial):
    a=initial;b=num(r,'clean_target_stick_support_speed_rms_m_s')
    return (a-b)/a if np.isfinite(a) and a>1e-8 and np.isfinite(b) else np.nan
def boot(x,seed=3407):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return (np.nan,np.nan,np.nan)
    rng=np.random.default_rng(seed);b=rng.choice(x,(5000,len(x)),replace=True).mean(1)
    return (float(x.mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975)))
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='/disk2/janine/physmard_ae_recovery');p.add_argument('--out',default='research/first-principles-ae-recovery/results');a=p.parse_args();root=pathlib.Path(a.root);out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
 files=[root/'archived_optimization_trajectory.csv',root/'diagnostic_optimization_trajectory.csv']
 rows=[]
 for f in files:
  if f.exists():rows+=load(f)
 if not rows:raise SystemExit('No optimization trajectories found')
 initial={(r['panel'],r['source'],r['kind'],r['sign'],r['method']):num(r,'clean_target_stick_support_speed_rms_m_s') for r in rows if int(r['step'])==0}
 metrics=['clean_world_pos_rmse_all','clean_world_vel_rmse_h_all','clean_root_vel_rmse_h_all','clean_root_traj_rmse_h','clean_root_path_change_m','clean_root_relative_joint_speed_m_s','clean_target_stick_support_speed_rms_m_s','clean_target_stick_drift_m','clean_target_stick_jitter_m_s2','clean_slide_support_speed_m_s','clean_air_foot_speed_m_s','clean_opposite_air_joint_vel_change_m_s','clean_upper_body_pos_change_m','clean_outside_interval_max_excursion_m','clean_bone_length_rmse_mm','clean_bone_temporal_sd_mm','initialAE_target_stick_support_speed_rms_m_s','initialAE_world_pos_rmse_all','initialAE_root_path_change_m']
 # One observation per original source: average paired signs and cases within
 # each corruption family before the source bootstrap.
 agg=[]
 for panel in sorted({r['panel'] for r in rows}):
  for kind in sorted({r['kind'] for r in rows if r['panel']==panel}):
   for method in sorted({r['method'] for r in rows if r['panel']==panel}):
    for step in sorted({int(r['step']) for r in rows if r['panel']==panel and r['method']==method}):
     sub=[r for r in rows if r['panel']==panel and r['kind']==kind and r['method']==method and int(r['step'])==step]
     src={}
     for r in sub:
      s=src.setdefault(r['source'],{})
      for m in metrics:s.setdefault(m,[]).append(num(r,m))
      s.setdefault('reduction',[]).append(reduction(r,initial.get((r['panel'],r['source'],r['kind'],r['sign'],r['method']),np.nan)))
     for m in metrics+['reduction']:
      vals=[np.nanmean(v[m]) for v in src.values() if m in v and np.isfinite(v[m]).any()]
      mu,lo,hi=boot(vals)
      agg.append(dict(panel=panel,kind=kind,method=method,step=step,metric=m,sources=len(vals),mean=mu,CI_low=lo,CI_high=hi))
 with open(out/'stage4_optimization_aggregate.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=agg[0]);w.writeheader();w.writerows(agg)
 # First observed checkpoint reaching each target; source bootstrap is over
 # sources that reach that target, while reach rate uses all eligible sources.
 matched=[]
 levels=(.10,.25,.50)
 for panel in sorted({r['panel'] for r in rows}):
  for kind in sorted({r['kind'] for r in rows if r['panel']==panel and r['kind']!='clean'}):
   for method in sorted({r['method'] for r in rows if r['panel']==panel}):
    sub=[r for r in rows if r['panel']==panel and r['kind']==kind and r['method']==method]
    sources=sorted({r['source'] for r in sub})
    for level in levels:
     sourcevals={}
     for sid in sources:
      sr=[r for r in sub if r['source']==sid]
      # Signs remain paired within source. Require every signed condition to
      # reach the target; report this conservative common-support criterion.
      bycase={}
      for r in sr:bycase.setdefault((r['kind'],r['sign']),[]).append(r)
      reaches=[]
      for case,rr in bycase.items():
       rr=sorted(rr,key=lambda x:int(x['step']))
       hit=next((x for x in rr if reduction(x,initial.get((x['panel'],x['source'],x['kind'],x['sign'],x['method']),np.nan))>=level),None)
       reaches.append(hit)
      if reaches and all(x is not None for x in reaches):
       sourcevals[sid]={m:np.nanmean([num(x,m) for x in reaches]) for m in metrics}
       sourcevals[sid]['step']=np.mean([int(x['step']) for x in reaches])
     for m in ['step']+metrics:
      vals=[x[m] for x in sourcevals.values() if np.isfinite(x[m])]
      mu,lo,hi=boot(vals)
      matched.append(dict(panel=panel,kind=kind,method=method,target_reduction=level,eligible_sources=len(sources),reaching_sources=len(sourcevals),reach_fraction=len(sourcevals)/max(1,len(sources)),metric=m,mean=mu,CI_low=lo,CI_high=hi))
 with open(out/'stage4_matched_reductions.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=matched[0]);w.writeheader();w.writerows(matched)
 paired=[]
 report_metrics=['clean_target_stick_support_speed_rms_m_s','clean_target_stick_drift_m','clean_root_path_change_m','clean_world_vel_rmse_h_all','clean_root_relative_joint_speed_m_s','clean_air_foot_speed_m_s','clean_slide_support_speed_m_s','clean_target_stick_jitter_m_s2','clean_bone_length_rmse_mm','initialAE_outside_interval_max_excursion_m']
 for panel in sorted({r['panel'] for r in rows}):
  for kind in sorted({r['kind'] for r in rows if r['panel']==panel}):
   for method in sorted({r['method'] for r in rows if r['panel']==panel and r['method'] not in ('noopt','prox_only')}):
    for metric in report_metrics:
     # Paired source/sign rows, then average signs within the source.
     cand={(x['source'],x['sign']):x for x in rows if x['panel']==panel and x['kind']==kind and x['method']==method and int(x['step'])==100}
     ctrl={(x['source'],x['sign']):x for x in rows if x['panel']==panel and x['kind']==kind and x['method']=='prox_only' and int(x['step'])==100}
     bysrc={}
     for key,x in cand.items():
      y=ctrl.get(key)
      if y is None:continue
      a0,b0=num(x,metric),num(y,metric)
      if np.isfinite(a0) and np.isfinite(b0):bysrc.setdefault(key[0],[]).append(a0-b0)
     vals=[np.mean(v) for v in bysrc.values()]
     mu,lo,hi=boot(vals)
     paired.append(dict(panel=panel,kind=kind,method=method,control='prox_only',step=100,metric=metric,sources=len(vals),paired_difference=mu,CI_low=lo,CI_high=hi,control_mean=float(np.mean([num(x,metric) for x in ctrl.values()])) if ctrl else np.nan,method_mean=float(np.mean([num(x,metric) for x in cand.values()])) if cand else np.nan))
 with open(out/'stage4_paired_differences.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=paired[0]);w.writeheader();w.writerows(paired)
 # Trade-off plot at final step. Sticking RMS reduction vs root-path change.
 fig,axs=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
 for ax,panel in zip(axs,sorted({r['panel'] for r in rows})):
  for method in ('prox_full_physics','prox_velocity_only','prox_velocity_local_tokens','latent_proximity_full_physics','oracle_clean_proximity_full_physics'):
   rr=[r for r in rows if r['panel']==panel and r['method']==method and int(r['step'])==100 and r['kind']!='clean']
   if not rr:continue
   xx=[];yy=[]
   for sid in sorted({r['source'] for r in rr}):
    q=[r for r in rr if r['source']==sid]
    xx.append(np.nanmean([reduction(r,initial.get((r['panel'],r['source'],r['kind'],r['sign'],r['method']),np.nan)) for r in q]))
    yy.append(np.nanmean([num(r,'clean_root_path_change_m') for r in q]))
   ax.scatter(xx,yy,s=18,alpha=.65,label=method)
  ax.axvline(0,color='k',lw=.6);ax.axhline(0,color='k',lw=.6);ax.set_title(panel);ax.set_xlabel('STICK support RMS reduction fraction');ax.grid(alpha=.2)
 axs[0].set_ylabel('Root path change vs recorded motion (m)');axs[-1].legend(fontsize=7,loc='best');fig.tight_layout();fig.savefig(out/'stage4_tradeoff.png',dpi=160);plt.close(fig)
 print(f'wrote {len(agg)} aggregate rows, {len(matched)} matched rows; panels={sorted({r["panel"] for r in rows})}')
if __name__=='__main__':main()
