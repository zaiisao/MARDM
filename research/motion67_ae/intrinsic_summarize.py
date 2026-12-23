"""Four-arm paired summaries with bootstrap clustered by source family."""
import csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/motion67_ae/results/intrinsic';BASE=ROOT/'research/motion67_ae/results/per_motion.csv'
ARMS=('native','cawd','motion67','intrinsic');CONTRASTS=('intrinsic-native','intrinsic-cawd','intrinsic-motion67')
METRICS=('rootvel','drift_err','jitter_err','bone','shin','footbone','footvel','allvel','viswing','rootchange','speed','total_speed','upper_speed','root_travel','world','rel','root_speed_bias_cm_s','root_speed_ratio','direction_error_deg','root_displacement_error_cm','fixed_length_max_abs_mm','planted_speed_rms_cm_s','planted_disp_cm','planted_jitter_mm','airborne_foot_speed_m_s','airborne_lift_cm','ground_penetration_mean_mm','whole_body_speed_m_s','hip_velocity_error_cm_s','knee_velocity_error_cm_s','root_velocity_rmse_horizontal_cm_s','root_velocity_rmse_vertical_cm_s','gt_root_speed_m_s','pred_root_speed_m_s','gt_root_velocity_jitter_cm_s','pred_root_velocity_jitter_cm_s','root_velocity_jitter_error_cm_s')
def load(p):return list(csv.DictReader(p.open()))
def val(r,k):
 try:x=float(r[k]);return x if np.isfinite(x) else np.nan
 except (KeyError,ValueError):return np.nan
def main():
 old=load(BASE);new=load(OUT/'per_motion.csv');offline=load(ROOT/'research/motion67_ae/results/offline/per_motion.csv');phys={(r['panel'],int(r['step']),r['motion_id'],r['arm']):r for r in offline};rows=[]
 for arm in ('native','cawd','motion67'):
  for r in old:
   if r['arm']==arm:
    z=dict(r);z['representation']=arm
    p=phys.get((r['panel'],int(r['step']),r['motion_id'],arm))
    if p:
     for k,v in p.items():
      if k not in z:z[k]=v
     z.update(root_speed_bias_cm_s=p['signed_root_speed_bias_cm_s'],root_speed_ratio=p['root_speed_ratio'],direction_error_deg=p['directional_error_deg'],root_displacement_error_cm=p['root_displacement_error_cm'],planted_speed_rms_cm_s=float(p['planted_speed_pred_rms_cm_s'])*100,planted_disp_cm=p['planted_displacement_pred_cm'],planted_jitter_mm=p['planted_jitter_pred_mm'],airborne_foot_speed_m_s=p['air_speed_pred_m_s'],airborne_lift_cm=p['air_lift_pred_cm'],ground_penetration_mean_mm=p['penetration_mean_mm'],whole_body_speed_m_s=p['total_joint_speed_m_s'])
    rows.append(z)
 rows.extend([{**r,'representation':'intrinsic','root_travel':r.get('root_travel_m',np.nan)} for r in new])
 # Full four-arm means by panel and checkpoint.
 summaries=[]
 for pn in ('primary','secondary'):
  for step in (1000,2000,5000,10000):
   for arm in ARMS:
    q=[r for r in rows if r['panel']==pn and int(float(r['step']))==step and r['representation']==arm]
    s=dict(panel=pn,step=step,arm=arm,n=len(q));s.update({k:float(np.nanmean([val(x,k) for x in q])) for k in METRICS if q and any(k in x for x in q)});summaries.append(s)
 fields=list(dict.fromkeys(k for r in summaries for k in r))
 with (OUT/'four_arm_summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(summaries)
 rng=np.random.default_rng(3407);paired=[]
 for pn in ('primary','secondary'):
  for step in (1000,2000,5000,10000):
   cand={(r['motion_id']):r for r in rows if r['panel']==pn and int(float(r['step']))==step and r['representation']=='intrinsic'}
   for control in ('native','cawd','motion67'):
    ctl={r['motion_id']:r for r in rows if r['panel']==pn and int(float(r['step']))==step and r['representation']==control};ids=sorted(cand.keys()&ctl.keys())
    for metric in METRICS:
     vals=np.asarray([val(cand[i],metric)-val(ctl[i],metric) for i in ids]);ok=np.isfinite(vals);ids0=np.asarray(ids)[ok];vals=vals[ok]
     if not len(vals):continue
     families={str(i).lstrip('M'):[] for i in ids0}
     for i,v in zip(ids0,vals):families[str(i).lstrip('M')].append(float(v))
     fam=np.asarray([np.mean(v) for v in families.values()]);boots=fam[rng.integers(0,len(fam),(10000,len(fam)))].mean(1);worst=int(np.argmax(vals))
     paired.append(dict(panel=pn,step=step,contrast=f'intrinsic-{control}',metric=metric,n_sources=len(vals),n_source_families=len(fam),mean_difference=float(vals.mean()),ci95_low=float(np.quantile(boots,.025)),ci95_high=float(np.quantile(boots,.975)),p10=float(np.quantile(vals,.1)),median=float(np.median(vals)),p90=float(np.quantile(vals,.9)),worst_motion=str(ids0[worst]),worst_difference=float(vals[worst])))
 with (OUT/'paired_differences.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
 # GT-speed strata. Use the intrinsic row's reference speed for exact matched source IDs.
 strat=[]
 for pn in ('primary','secondary'):
  for step in (1000,2000,5000,10000):
   ref={r['motion_id']:r for r in new if r['panel']==pn and int(r['step'])==step}
   for mid,r0 in ref.items():
    v=val(r0,'gt_root_speed_m_s');b='<0.1' if v<.1 else ('0.1-0.3' if v<.3 else ('0.3-0.6' if v<.6 else '>=0.6'))
    for arm in ARMS:
     r=next((x for x in rows if x['panel']==pn and x['motion_id']==mid and int(float(x['step']))==step and x['representation']==arm),None)
     if r:strat.append(dict(panel=pn,step=step,stratum=b,arm=arm,motion_id=mid,gt_root_speed_m_s=v,rootvel=val(r,'rootvel'),bone=val(r,'bone'),world=val(r,'world'),rel=val(r,'rel'),root_speed_bias_cm_s=val(r,'root_speed_bias_cm_s')))
 with (OUT/'speed_strata_per_motion.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(strat[0]));w.writeheader();w.writerows(strat)
 summary=[]
 for k in sorted(set((r['panel'],r['step'],r['stratum'],r['arm']) for r in strat)):
  q=[r for r in strat if (r['panel'],r['step'],r['stratum'],r['arm'])==k];summary.append(dict(panel=k[0],step=k[1],gt_speed_bin_m_s=k[2],arm=k[3],n=len(q),**{m:float(np.nanmean([val(x,m) for x in q])) for m in ('rootvel','bone','world','rel','root_speed_bias_cm_s')}))
 with (OUT/'speed_strata_summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 print('wrote',len(summaries),'arm summaries and',len(paired),'paired contrasts')
if __name__=='__main__':main()
