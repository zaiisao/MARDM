"""Summarize common successful latent interventions without hiding failures."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument('--files',nargs='+',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 data={Path(f).stem.split('_')[1]:json.load(open(f)) for f in a.files}
 result=[]
 for arm,rows in data.items():
  for kind in ['speed','endpoint']:
   for mask in [1.,.5,.25]:
    subset=[r for r in rows if r['kind']==kind and r['mask']==mask]
    common=set(r['motion_id'] for r in subset if r['status']=='reached')
    for other in data.values():
     common &= set(r['motion_id'] for r in other if r['kind']==kind and r['mask']==mask and r['status']=='reached')
    good=[r for r in subset if r['motion_id'] in common]
    metrics={}
    for k in ['root_travel_m','body_speed_m_s','upper_speed_m_s','swing_speed_m_s','stick','drift_err','jitter_err','bone']:
     vals=[r[k+'_after']-r[k+'_before'] for r in good if k+'_before' in r and np.isfinite(r[k+'_after']-r[k+'_before'])]
     metrics[k]=dict(mean_delta=float(np.mean(vals)) if vals else None,n=len(vals))
    fd=[abs(r['analytic']-r['finite_difference'])/max(abs(r['analytic']),1e-20) for r in subset if 'analytic' in r]
    result.append(dict(arm=arm,kind=kind,mask=mask,n=len(subset),reached=sum(r['status']=='reached' for r in subset),
                       near_zero=sum(r['status']=='near_zero' for r in subset),common_success=len(good),
                       mean_target_rms_reduction=float(np.mean([1-np.sqrt(r['final']/r['initial']) for r in good])) if good else None,
                       max_fd_relative_error=max(fd) if fd else None,metrics=metrics))
 with Path(a.out).open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
if __name__=='__main__':main()
