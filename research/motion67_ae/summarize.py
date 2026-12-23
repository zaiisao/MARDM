"""Paired source-cluster bootstrap; retain missing and failed cases in counts."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from common import SOURCE,BASE
METRICS=['world','rel','root','footpos','rootvel','footvel','allvel','bone','shin','footbone','drift','drift_err','peak','jitter','jitter_err','stick','stick_err','viswing','rootchange','speed','bchange','jerk','phase0','phase1','phase2','phase3','root_travel_m','root_speed_m_s','body_speed_m_s','upper_speed_m_s','swing_speed_m_s','shin_length_cm','foot_length_cm']
def finite(v):
 try:return float(v) if np.isfinite(float(v)) else np.nan
 except (ValueError,TypeError):return np.nan
def source(mid):return mid[1:] if mid.startswith('M') else mid
def main():
 p=argparse.ArgumentParser();p.add_argument('--dir',required=True);p.add_argument('--steps',type=int,nargs='+',required=True);p.add_argument('--native-dir');p.add_argument('--out',required=True);a=p.parse_args()
 root=Path(a.dir);result={'steps':a.steps,'means':[],'paired':[],'note':'Mean per source; paired source-cluster bootstrap 2000 resamples, seed 3407. Units follow panel.py.'}
 rng=np.random.default_rng(3407)
 train_ids=set(x.lstrip('M') for x in (Path('/disk1/jaehoon/motion-diffusion-model-dataset/HumanML3D')/'train.txt').read_text().splitlines())
 for step in a.steps:
  for panel in ['primary','secondary']:
   data={}
   for arm in ['native','cawd','motion67']:
    armroot=Path(a.native_dir) if arm=='native' and a.native_dir else root
    f=armroot/f'{arm}_{step:05d}_{panel}.csv'
    if not f.exists():continue
    with f.open() as h: rows=list(csv.DictReader(h))
    mf=armroot/f'movement_{arm}_{step:05d}_{panel}.csv'
    if mf.exists():
     with mf.open() as h: extra={r['motion_id']:r for r in csv.DictReader(h)}
     for r in rows:
      if r['motion_id'] in extra and extra[r['motion_id']]['status']=='ok':
       r.update({k:v for k,v in extra[r['motion_id']].items() if k not in ['status','arm','step','panel','motion_id']})
    data[arm]={r['motion_id']:r for r in rows}
    for metric in METRICS:
     groups=defaultdict(list)
     for r in rows:
      if r['status']=='ok' and source(r['motion_id']) not in train_ids and np.isfinite(finite(r.get(metric))):
       groups[source(r['motion_id'])].append(finite(r.get(metric)))
     vals=[np.mean(v) for v in groups.values()]
     result['means'].append(dict(step=step,panel=panel,arm=arm,metric=metric,mean=float(np.mean(vals)) if vals else None,n_sources=len(vals),n_rows=len(rows),n_failed=sum(r['status']!='ok' for r in rows),n_overlap=sum(source(r['motion_id']) in train_ids for r in rows)))
   for aa,bb in [('cawd','native'),('motion67','native'),('motion67','cawd')]:
    if aa not in data or bb not in data:continue
    for metric in METRICS:
     groups=defaultdict(list)
     for mid in sorted(data[aa].keys() & data[bb].keys()):
      if source(mid) in train_ids:continue
      x,y=data[aa][mid],data[bb][mid]
      u,v=finite(x.get(metric)),finite(y.get(metric))
      if x['status']==y['status']=='ok' and np.isfinite(u+v):groups[source(mid)].append(u-v)
     vals=np.array([np.mean(v) for v in groups.values()])
     if len(vals):
      boots=vals[rng.integers(0,len(vals),size=(2000,len(vals)))].mean(1)
      result['paired'].append(dict(step=step,panel=panel,contrast=aa+' - '+bb,metric=metric,delta=float(vals.mean()),ci95=np.quantile(boots,[.025,.975]).tolist(),n_sources=len(vals)))
 with Path(a.out).open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
if __name__=='__main__':main()
