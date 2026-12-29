#!/usr/bin/env python3
"""Source-cluster summaries for frozen Stage 5 trajectory gradients and JVPs."""
import csv,gzip
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results'
def readgz(path):
 with gzip.open(path,'rt') as f:return list(csv.DictReader(f))
def boot(v,seed):
 x=np.asarray(v,float);x=x[np.isfinite(x)]
 if not len(x):return np.nan,np.nan,np.nan
 y=np.random.default_rng(seed).choice(x,(20000,len(x)),replace=True).mean(1)
 return float(x.mean()),float(np.quantile(y,.025)),float(np.quantile(y,.975))
def aggregate(rows,keys,metrics):
 grouped={}
 for r in rows:
  k=tuple(r[x] for x in keys);grouped.setdefault(k,{}).setdefault(r['source'],{}).setdefault(r['sign'],[]).append(r)
 out=[]
 for ix,(k,sources) in enumerate(sorted(grouped.items())):
  for metric in metrics:
   values=[]
   for source,signs in sources.items():
    signs_v=[]
    for entries in signs.values():
     vals=[float(x[metric]) for x in entries if x.get(metric) not in ('','nan')]
     if vals:signs_v.append(float(np.mean(vals)))
    if signs_v:values.append(float(np.mean(signs_v)))
   m,lo,hi=boot(values,53000+ix*len(metrics)+metrics.index(metric))
   out.append(dict(**dict(zip(keys,k)),metric=metric,sources=len(values),mean=m,median=float(np.median(values)) if values else np.nan,CI_low=lo,CI_high=hi))
 return out
def write(path,rows):
 if rows:
  with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

g=readgz(OUT/'stage5_trajectory_gradients_per_source.csv.gz')
# Focus the source-bootstrap table on the primary local-context endpoint and the
# three named nonzero diagnostic timesteps; the full all-context per-source file remains available.
g=[r for r in g if r['context']=='local_mask' and ((r['t']=='0' and r['scale_mode']=='endpoint_weighted') or (r['t'] in ('12','40','49') and r['scale_mode']=='unweighted'))]
gm=('ratio_pos_recon','ratio_vel_recon','ratio_phys_recon','cosine_recon_phys','cosine_negative_total_recovery')
write(OUT/'stage5_trajectory_gradient_summary.csv',aggregate(g,['panel','kind','context','t','scale_mode','arm'],gm))

j=readgz(OUT/'stage5_trajectory_jvp_per_source.csv.gz')
for r in j:
 r['sign']='1'
 r['direct_stick_change_m_s']=float(r['direct_stick_rms'])-float(r['base_stick_rms'])
 r['mediated_stick_change_m_s']=float(r['mediated_stick_rms'])-float(r['base_stick_rms'])
 d=float(r['base_stick_rms'])-float(r['direct_stick_rms'])
 r['benefit_retained_fraction']=(float(r['base_stick_rms'])-float(r['mediated_stick_rms']))/d if abs(d)>1e-8 else np.nan
 r['direct_body_velocity_change']=float(r['direct_body_velocity_rmse'])-float(r['base_body_velocity_rmse'])
 r['mediated_body_velocity_change']=float(r['mediated_body_velocity_rmse'])-float(r['base_body_velocity_rmse'])
 r['direct_root_traj_change']=float(r['direct_root_trajectory_rmse'])-float(r['base_root_trajectory_rmse'])
 r['mediated_root_traj_change']=float(r['mediated_root_trajectory_rmse'])-float(r['base_root_trajectory_rmse'])
jm=('direct_stick_change_m_s','mediated_stick_change_m_s','benefit_retained_fraction','direct_body_velocity_change','mediated_body_velocity_change','direct_root_traj_change','mediated_root_traj_change','direct_root_velocity_error','mediated_root_velocity_error','direct_relative_foot_velocity_error','mediated_relative_foot_velocity_error','jvp_finite_difference_relative_error','direct_mediated_latent_cosine')
write(OUT/'stage5_jvp_summary.csv',aggregate(j,['panel','kind','t','arm'],jm))

fig,ax=plt.subplots(figsize=(7,5))
for arm in sorted({r['arm'] for r in j}):
 q=[r for r in j if r['arm']==arm]
 x=[(float(r['base_stick_rms'])-float(r['direct_stick_rms']))*1000 for r in q]
 y=[(float(r['base_stick_rms'])-float(r['mediated_stick_rms']))*1000 for r in q]
 ax.scatter(x,y,s=18,alpha=.55,label=arm)
ax.axhline(0,color='.6');ax.axvline(0,color='.6');ax.plot([-12,12],[-12,12],color='.5',linestyle='--')
ax.set(xlabel='Direct latent STICK benefit (mm/s)',ylabel='Denoiser-mediated STICK benefit (mm/s)',title='Frozen denoiser transfer at matched latent RMS step')
ax.legend(ncol=4,fontsize=8);fig.tight_layout();fig.savefig(OUT/'stage5_direct_vs_mediated.png',dpi=170);plt.close(fig)
print('wrote source-cluster Stage 5 gradient and JVP summaries')
