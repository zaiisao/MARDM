import csv,gzip
from pathlib import Path
import numpy as np
ROOT=Path('research/first-principles-ae-recovery/results')
OUT=Path('research/first-principles-denoiser-recovery/results/stage4_oracle_paired.csv')
metrics=['clean_target_stick_support_speed_rms_m_s','clean_target_stick_drift_m','clean_world_vel_rmse_h_all','clean_root_traj_rmse_h','clean_root_relative_joint_vel_rmse_h','clean_outside_interval_max_excursion_m']
rng=np.random.default_rng(3407); out=[]
for panel in ('archived','diagnostic'):
 with gzip.open(ROOT/f'stage4_{panel}_per_source.csv.gz','rt') as f: rows=list(csv.DictReader(f))
 for kind in ('foot_drift','root_drift','foot_jitter','root_jitter','clean'):
  selected=[r for r in rows if r['kind']==kind and r['step']=='100' and r['method'] in ('oracle_clean_reconstruction_only','oracle_clean_proximity_full_physics')]
  idx={}
  for r in selected: idx.setdefault((r['source'],r['sign']),{})[r['method']]=r
  pair={}
  for (src,sgn),v in idx.items():
   if len(v)!=2: continue
   pair.setdefault(src,[]).append(v)
  for metric in metrics:
   diffs=[]; av=[]; bv=[]
   for src, vv in pair.items():
    xa=np.mean([float(x['oracle_clean_reconstruction_only'][metric]) for x in vv])
    xb=np.mean([float(x['oracle_clean_proximity_full_physics'][metric]) for x in vv])
    if np.isfinite(xa) and np.isfinite(xb): av.append(xa);bv.append(xb);diffs.append(xb-xa)
   d=np.asarray(diffs); boot=np.mean(rng.choice(d,(10000,len(d)),replace=True),axis=1) if len(d) else np.array([np.nan])
   out.append(dict(panel=panel,kind=kind,metric=metric,sources=len(d),A_recon_only=np.mean(av) if av else np.nan,B_recon_plus_physics=np.mean(bv) if bv else np.nan,paired_B_minus_A=np.mean(d) if len(d) else np.nan,CI_low=np.quantile(boot,.025) if len(d) else np.nan,CI_high=np.quantile(boot,.975) if len(d) else np.nan))
OUT.parent.mkdir(exist_ok=True,parents=True)
with OUT.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
print(OUT)
for r in out:
 if r['metric'] in metrics[:3]:print(r)
