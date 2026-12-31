#!/usr/bin/env python3
"""Compact per-edge five-objective replay rows into source-cluster summaries."""
import argparse, csv, glob, os, random
from collections import defaultdict

FIELDS = ["split", "update_replicate", "arm", "source_id", "foot_side", "objective_group",
          "edges", "reference_speed_cm_s", "predicted_before_cm_s", "predicted_after_cm_s",
          "abs_error_before_cm_s", "abs_error_after_cm_s", "error_reduction_cm_s",
          "fraction_desired_direction", "fraction_error_improved"]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--server-root", required=True); ap.add_argument("--out-dir", required=True); a=ap.parse_args()
    os.makedirs(a.out_dir,exist_ok=True)
    sums=defaultdict(lambda:[0.0]*9)
    for path in glob.glob(os.path.join(a.server_root,"train_r*","five_target_edges_*.csv"))+glob.glob(os.path.join(a.server_root,"heldout_r*","five_target_edges_*.csv")):
        update_rep=int(os.path.basename(os.path.dirname(path)).rsplit("r",1)[1])
        with open(path,newline="") as f:
            for r in csv.DictReader(f):
                key=(r["split"],update_rep,r["arm"],r["source_id"],r["foot_side"],r["objective_group"])
                x=sums[key]; x[0]+=1
                x[1]+=float(r["reference_speed_m_s"])*100
                x[2]+=float(r["predicted_speed_before_m_s"])*100
                x[3]+=float(r["predicted_speed_after_m_s"])*100
                x[4]+=float(r["absolute_error_before_m_s"])*100
                x[5]+=float(r["absolute_error_after_m_s"])*100
                x[6]+=int(str(r["moved_in_desired_direction"]).lower()=="true")
                x[7]+=int(str(r["absolute_error_improved"]).lower()=="true")
                x[8]+=float(r["speed_change_m_s"])*100
    source_rows=[]
    for k,x in sums.items():
        split,rep,arm,sid,foot,group=k; n=x[0]
        source_rows.append(dict(zip(FIELDS,[split,rep,arm,sid,foot,group,int(n),x[1]/n,x[2]/n,x[3]/n,x[4]/n,x[5]/n,(x[4]-x[5])/n,x[6]/n,x[7]/n])))
    p=os.path.join(a.out_dir,"source_foot_group.csv")
    with open(p,"w",newline="") as f:
        w=csv.DictWriter(f,FIELDS); w.writeheader(); w.writerows(source_rows)
    # Source-balanced summaries: first average both feet within source, then
    # bootstrap sources while preserving their paired arm rows.
    by=defaultdict(list)
    for r in source_rows:
        by[(r["split"],r["update_replicate"],r["arm"],r["objective_group"],r["source_id"])].append(r)
    source={k:{m:sum(float(z[m]) for z in v)/len(v) for m in FIELDS[7:]} for k,v in by.items()}
    groups=sorted({k[3] for k in source}); outputs=[]
    rng=random.Random(917304)
    for split,rep in sorted({(k[0],k[1]) for k in source}):
      arms=sorted({k[2] for k in source if k[:2]==(split,rep)})
      for group in groups:
        ids=sorted({k[4] for k in source if k[:2]==(split,rep) and k[3]==group})
        for arm in arms:
          rr=[source[(split,rep,arm,group,s)] for s in ids if (split,rep,arm,group,s) in source]
          if not rr: continue
          for metric in ("error_reduction_cm_s","fraction_desired_direction","fraction_error_improved","predicted_before_cm_s","predicted_after_cm_s"):
            vals=[x[metric] for x in rr]; mean=sum(vals)/len(vals); med=sorted(vals)[len(vals)//2]
            outputs.append(dict(split=split,update_replicate=rep,objective_group=group,arm=arm,metric=metric,sources=len(vals),mean=mean,median=med,ci_low="",ci_high=""))
        # Paired source bootstrap in error reduction relative to same frozen draw.
        base={s:source[(split,rep,"0_frozen",group,s)]["error_reduction_cm_s"] for s in ids if (split,rep,"0_frozen",group,s) in source}
        for arm in arms:
          if arm=="0_frozen": continue
          paired={s:source[(split,rep,arm,group,s)]["error_reduction_cm_s"]-base[s] for s in base if (split,rep,arm,group,s) in source}
          vals=list(paired.values())
          if not vals: continue
          boots=[]
          for _ in range(4000):
            boots.append(sum(vals[rng.randrange(len(vals))] for __ in vals)/len(vals))
          boots.sort()
          outputs.append(dict(split=split,update_replicate=rep,objective_group=group,arm=arm,metric="paired_error_reduction_vs_frozen_cm_s",sources=len(vals),mean=sum(vals)/len(vals),median=sorted(vals)[len(vals)//2],ci_low=boots[int(.025*len(boots))],ci_high=boots[int(.975*len(boots))]))
    q=os.path.join(a.out_dir,"source_balanced_summary.csv")
    with open(q,"w",newline="") as f:
      w=csv.DictWriter(f,fieldnames=list(outputs[0]));w.writeheader();w.writerows(outputs)
    print(f"wrote {p} ({len(source_rows)} rows) and {q} ({len(outputs)} rows)")
if __name__=="__main__": main()
