import csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; P=ROOT/'research/motion67_ae/results'
def main():
 rows=list(csv.DictReader((P/'per_motion.csv').open())); metrics=['drift','drift_err','jitter','jitter_err','rootvel','footvel','allvel','bone','shin','footbone','viswing','rootchange','speed','bchange','upper_speed','total_speed','root_travel','phase0','phase1','phase2','phase3']
 summary={}; paired=[]; rng=np.random.default_rng(3407)
 for panel in sorted(set(r['panel'] for r in rows)):
  for step in sorted(set(int(r['step']) for r in rows)):
   aa=[r for r in rows if r['panel']==panel and int(r['step'])==step]
   summary[f'{panel}/step{step}']={}
   for arm in ['native','cawd','motion67']:
    sub=[r for r in aa if r['arm']==arm];summary[f'{panel}/step{step}'][arm]={k:float(np.nanmean([float(r[k]) for r in sub if r.get(k,'') not in ('','nan')])) for k in metrics if sub and k in sub[0]}
   for metric in metrics:
    for control in ['native','cawd']:
     left={r['motion_id']:r for r in aa if r['arm']=='motion67'};right={r['motion_id']:r for r in aa if r['arm']==control}; ids=sorted(left.keys()&right.keys())
     if not ids or metric not in left[ids[0]]:continue
     vals=[(i,float(left[i][metric])-float(right[i][metric])) for i in ids]; vals=[(i,v) for i,v in vals if np.isfinite(v)]; ids=[i for i,_ in vals]; d=np.array([v for _,v in vals])
     if not len(d):continue
     boots=np.mean(d[rng.integers(0,len(d),(10000,len(d)))],axis=1)
     paired.append(dict(panel=panel,step=step,contrast='motion67-'+control,metric=metric,n=len(d),mean_difference=float(d.mean()),ci95_low=float(np.quantile(boots,.025)),ci95_high=float(np.quantile(boots,.975)),worst_regression=float(d.max()),worst_motion=ids[int(np.argmax(d))]))
 (P/'paired_summary.json').write_text(json.dumps({'means':summary,'paired':paired},indent=2,allow_nan=True)+'\n')
 with (P/'paired_differences.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(paired[0]) if paired else []);w.writeheader();w.writerows(paired)
 print('wrote paired comparisons',len(paired))
if __name__=='__main__':main()
