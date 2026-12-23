"""Source-paired summaries for fixed archived P3 transition masks."""
import csv
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parents[2]/'research/motion67_ae/results/intrinsic'
def main():
 rows=list(csv.DictReader((OUT/'fixed_p3_support.csv').open()));rng=np.random.default_rng(3407);summary=[];paired=[]
 for state in ('stick','slide'):
  for geometry in ('pad','toe_tip'):
   for arm in ('native','cawd','motion67','intrinsic'):
    q=[r for r in rows if r['state_class']==state and r['geometry']==geometry and r['arm']==arm];active=[r for r in q if int(r['contact_edges'])>0]
    numer=sum(int(r['contact_edges']) for r in q);denom=sum(int(r['contact_edges'])/float(r['contact_edge_coverage']) for r in q if float(r['contact_edge_coverage'])>0)
    summary.append(dict(state_class=state,geometry=geometry,arm=arm,n=len(q),n_with_contact=len(active),active_clip_mean_speed_cm_s=float(np.mean([float(r['mean_speed_cm_s']) for r in active])) if active else np.nan,active_clip_mean_rms_speed_cm_s=float(np.mean([float(r['rms_speed_cm_s']) for r in active])) if active else np.nan,active_clip_mean_p90_cm_s=float(np.mean([float(r['p90_speed_cm_s']) for r in active])) if active else np.nan,mean_ground_truth_speed_cm_s=float(np.mean([float(r['gt_mean_speed_cm_s']) for r in active])) if active else np.nan,pooled_contact_edge_coverage=numer/max(denom,1)))
   ref={r['motion_id']:r for r in rows if r['state_class']==state and r['geometry']==geometry and r['arm']=='intrinsic' and int(r['contact_edges'])>0}
   for arm in ('native','cawd','motion67'):
    ctl={r['motion_id']:r for r in rows if r['state_class']==state and r['geometry']==geometry and r['arm']==arm};ids=sorted(i for i in ref if i in ctl and int(ctl[i]['contact_edges'])>0);v=np.asarray([float(ref[i]['rms_speed_cm_s'])-float(ctl[i]['rms_speed_cm_s']) for i in ids]);families={i.lstrip('M'):[] for i in ids}
    for i,d in zip(ids,v):families[i.lstrip('M')].append(float(d))
    f=np.asarray([np.mean(x) for x in families.values()]);boot=f[rng.integers(0,len(f),(10000,len(f)))].mean(1) if len(f) else np.array([np.nan]);paired.append(dict(state_class=state,geometry=geometry,contrast='intrinsic-'+arm,n=len(v),n_families=len(f),mean_difference_cm_s=float(v.mean()) if len(v) else np.nan,ci95_low=float(np.quantile(boot,.025)),ci95_high=float(np.quantile(boot,.975))))
 for name,data in [('fixed_p3_summary.csv',summary),('fixed_p3_paired.csv',paired)]:
  with (OUT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 print('wrote',len(summary),'absolute and',len(paired),'paired summaries')
if __name__=='__main__':main()
