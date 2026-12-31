#!/usr/bin/env python3
"""Paired source-bootstrap contrasts from the compact source/foot table."""
import argparse,csv
from collections import defaultdict
import numpy as np

def main():
 ap=argparse.ArgumentParser();ap.add_argument("source_rows");ap.add_argument("out_csv");ap.add_argument("--foot-out");ap.add_argument("--block-out");a=ap.parse_args()
 # Collapse feet within source before bootstrap; repeated validation applications
 # remain separate update-derived displacements over the same validation panel.
 raw=defaultdict(list)
 for r in csv.DictReader(open(a.source_rows)):
  k=(r['split'],int(r['update_replicate']),r['arm'],r['objective_group'],r['source_id'])
  raw[k].append(r)
 vals={k:{m:sum(float(x[m]) for x in rr)/len(rr) for m in ('error_reduction_cm_s','fraction_desired_direction','fraction_error_improved')} for k,rr in raw.items()}
 bygroup=defaultdict(dict)
 for (split,rep,arm,group,sid),v in vals.items(): bygroup[(split,rep,arm,group)][sid]=v
 rng=np.random.default_rng(196301); out=[]
 for split,rep,arm,group in bygroup:
  if arm in ('A_adamw','0_frozen'): continue
  paired_ids=sorted(set(bygroup[(split,rep,arm,group)]) & set(bygroup.get((split,rep,'A_adamw',group),{})))
  if not paired_ids: continue
  for metric in ('error_reduction_cm_s','fraction_desired_direction','fraction_error_improved'):
   diffs=[bygroup[(split,rep,arm,group)][sid][metric]-bygroup[(split,rep,'A_adamw',group)][sid][metric] for sid in paired_ids]
   arr=np.asarray(diffs,dtype=np.float64)
   idx=rng.integers(0,len(arr),size=(5000,len(arr)))
   boots=np.mean(arr[idx],axis=1)
   lo,hi=np.quantile(boots,[.025,.975])
   out.append(dict(split=split,update_replicate=rep,arm=arm,objective_group=group,metric=metric,sources=len(diffs),mean_paired_difference=float(np.mean(arr)),ci_low=lo,ci_high=hi))
 with open(a.out_csv,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 if a.foot_out:
  foot=defaultdict(list)
  for r in csv.DictReader(open(a.source_rows)):
   foot[(r['split'],int(r['update_replicate']),r['arm'],r['objective_group'],r['foot_side'],r['source_id'])].append(r)
  fv={k:{m:sum(float(x[m]) for x in rr)/len(rr) for m in ('error_reduction_cm_s','fraction_desired_direction','fraction_error_improved')} for k,rr in foot.items()}
  fb=defaultdict(dict)
  for (sp,rep,arm,g,side,sid),v in fv.items():fb[(sp,rep,arm,g,side)][sid]=v
  fo=[]
  for sp,rep,arm,g,side in fb:
   if arm in ('A_adamw','0_frozen'):continue
   ids=sorted(set(fb[(sp,rep,arm,g,side)])&set(fb.get((sp,rep,'A_adamw',g,side),{})))
   for metric in ('error_reduction_cm_s','fraction_desired_direction','fraction_error_improved'):
    diffs=np.asarray([fb[(sp,rep,arm,g,side)][sid][metric]-fb[(sp,rep,'A_adamw',g,side)][sid][metric] for sid in ids],dtype=np.float64)
    if not len(diffs):continue
    boots=np.mean(diffs[rng.integers(0,len(diffs),size=(5000,len(diffs)))],axis=1);lo,hi=np.quantile(boots,[.025,.975])
    fo.append(dict(split=sp,update_replicate=rep,arm=arm,objective_group=g,foot_side=side,metric=metric,sources=len(diffs),mean_paired_difference=float(diffs.mean()),ci_low=lo,ci_high=hi))
  with open(a.foot_out,'w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(fo[0]));w.writeheader();w.writerows(fo)
  print('wrote',a.foot_out,len(fo))
 if a.block_out:
  edges=defaultdict(list)
  for r in csv.DictReader(open(a.source_rows)):
   edges[(r['split'],int(r['update_replicate']),r['arm'],r['objective_group'])].append(r)
  bo=[]
  for k,rr in edges.items():
   den=sum(int(x['edges']) for x in rr)
   z=dict(split=k[0],update_replicate=k[1],arm=k[2],objective_group=k[3],edges=den)
   for m in ('error_reduction_cm_s','fraction_desired_direction','fraction_error_improved','predicted_before_cm_s','predicted_after_cm_s'):
    z[m]=sum(int(x['edges'])*float(x[m]) for x in rr)/den
   bo.append(z)
  with open(a.block_out,'w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(bo[0]));w.writeheader();w.writerows(bo)
  print('wrote',a.block_out,len(bo))
 print('wrote',a.out_csv,len(out))
if __name__=='__main__': main()
