"""Compact source-clustered summaries for the four-arm frozen replay."""
import csv, json, math, random
from collections import defaultdict
from pathlib import Path
import numpy as np
import run_replay

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/"results/four_arm_gradient_replay"
SERVER=Path("/disk2/janine/mardm_frozen_velocity_counterbalance/four_arm_gradient_replay")
ATTR=ROOT/"results/population_reversal_trace/attribution"

def read(path):
    with open(path,newline="") as f:return list(csv.DictReader(f))
def write(path,rows):
    if not rows:return
    with open(path,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def boot(values,seed=717,n=4000):
    if not values:return (None,None,None)
    x=np.asarray(values,float);rng=np.random.default_rng(seed); means=np.empty(n)
    for i in range(n):means[i]=rng.choice(x,len(x),replace=True).mean()
    return float(x.mean()),float(np.quantile(means,.025)),float(np.quantile(means,.975))
def by_source(rows,keys,value):
    z=defaultdict(list)
    for r in rows:z[tuple(r[k] for k in keys)].append(float(r[value]))
    return {k:float(np.mean(v)) for k,v in z.items()}

def main():
    updates=[]; blocks=[]; directions=[]; gram_rows=[]; order_rows=[]; coverage=[]; normmatched=defaultdict(list); align_rows=[]
    for rep in range(4):
        up=read(SERVER/f"four_arm_updates_{rep}.csv");updates.extend(up)
        br=read(SERVER/f"four_arm_motion_blocks_{rep}.csv");blocks.extend(br)
        dr=read(SERVER/f"four_arm_target_directions_{rep}.csv");directions.extend(dr)
        meta=json.loads((SERVER/f"four_arm_gradients_{rep}.json").read_text())[0]
        mblocks=meta.get("block_records",[])
        coverage.append({"split":"train" if rep<3 else "val","replicate":rep,"sources":64,"air_blocks":sum(x["family"]=="AIR" for x in mblocks),"slide_blocks":sum(x["family"]=="SLIDE" for x in mblocks),"singleton_blocks":sum(int(x["edges"])==1 for x in mblocks),"eligible_source_foot_family_targets":sum(int(x["replicate"])==rep for x in read(ATTR/f"population_attribution_{rep}.csv")),"excluded_source_foot_family_targets":256-sum(int(x["replicate"])==rep for x in read(ATTR/f"population_attribution_{rep}.csv"))})
        names=meta["group_names"];K=meta["group_gram"]
        for i in range(4):
            for j in range(i+1,4):
                ni=math.sqrt(max(0,K[i][i]));nj=math.sqrt(max(0,K[j][j]));dot=K[i][j]
                gram_rows.append({"replicate":rep,"split":"train" if rep<3 else "val","group_i":names[i],"group_j":names[j],"dot":dot,"cosine":dot/(ni*nj) if ni*nj else None,"native_conflict":dot<0})
        old=read(ATTR/f"population_attribution_{rep}.csv")
        wmap={k:float(v) for k,v in meta["split_weights_R2"].items()}
        coeffs={"A_native":[1.]*6,"B_balanced_R2":[wmap[n] for n in names],"C_PCGrad_native":meta["pcgrad_native_coefficients"]+[1.,1.],"D_balanced_PCGrad":meta["pcgrad_balanced_coefficients"]+[wmap[n] for n in names[4:]]}
        for arm,co in coeffs.items():
            for i,n in enumerate(names[:4]):
                d=sum(float(meta["group_gram"][i][j])*co[j] for j in range(6))
                for precision in (1,4,16,64):
                    align_rows.append({"replicate":rep,"split":"train" if rep<3 else "val","arm":arm,"precision":precision,"group":n,"dot_group_aux":d,"dot_group_full":float(meta["base_group_dots"][i])+precision*d,"group_weight":(1. if arm in ("A_native","C_PCGrad_native") else wmap[n])})
        nA=run_replay.quadratic_norm(coeffs["A_native"],meta["group_gram"])
        for arm,co in coeffs.items():
            nc=run_replay.quadratic_norm(co,meta["group_gram"]);f=nA/nc if nc>0 else 1.
            for row in old:
                vals=[float(row.get(f"D_group_{n}",0) or 0) for n in names]
                d=f*sum(a*b for a,b in zip(co,vals)); sign=float(row["correct_direction_sign"])
                for prec in (1,4,16,64):
                    normmatched[(row["split"],arm,prec,row["family"],row["fixed_category"])].append((sign*d,sign*(float(row["D_B"])+prec*d),nc/nA if nA else None))
        for seed_i in range(8):
            seed=414000+rep+seed_i*1009
            for arm,weights in (("C_PCGrad_native",[1.]*4),("D_balanced_PCGrad",[wmap[n] for n in names[:4]])):
                coeff,_,logs=run_replay.pcgrad_coefficients([row[:4] for row in K[:4]],weights,seed)
                near=[1.,1.] if arm.startswith("C_") else [wmap[n] for n in names[4:]]
                for prec in (1,4,16,64):
                    for family,cat in (("AIR","underpredicted"),("AIR","overpredicted"),("SLIDE","underpredicted"),("SLIDE","overpredicted")):
                        q=[]
                        for row in old:
                            if row["family"]!=family or row["fixed_category"]!=cat:continue
                            vals=[float(row.get(f"D_group_{n}",0) or 0) for n in names]
                            d=sum(coeff[i]*vals[i] for i in range(4))+sum(near[i]*vals[i+4] for i in range(2))
                            sign=float(row["correct_direction_sign"]);q.append((sign*d,sign*(float(row["D_B"])+prec*d)))
                        aux=[v[0] for v in q];full=[v[1] for v in q]
                        order_rows.append({"replicate":rep,"seed":seed,"arm":arm,"precision":prec,"family":family,"category":cat,"n_targets":len(q),"aux_correct_fraction":float(np.mean(np.asarray(aux)>0)) if q else None,"full_correct_fraction":float(np.mean(np.asarray(full)>0)) if q else None,"mean_Q_aux":float(np.mean(aux)) if q else None,"mean_Q_full":float(np.mean(full)) if q else None,"projections":len(logs)})

    # Independent R2 sign count using the prior source-foot target projections.
    r2={}
    for split in ("train","val"):
        rr=[r for r in directions if r["split"]==split and r["arm"] in ("A_native","B_balanced_R2") and r["precision"]=="1"]
        by={}
        for r in rr:by[(r["replicate"],r["source_id"],r["family"],r["foot"],r["arm"])]=r
        flips=eligible=0
        for k in list(by):
            if k[-1]!="A_native":continue
            other=by.get((*k[:-1],"B_balanced_R2"))
            if other is None:continue
            a=float(by[k]["Q_full"]);b=float(other["Q_full"])
            if abs(a)>1e-12 and abs(b)>1e-12:eligible+=1;flips+=((a>0)!=(b>0))
        r2[split]={"eligible_source_foot_targets":eligible,"native_vs_R2_sign_flips":flips,"fraction":flips/eligible if eligible else None}

    # Aggregate block outcomes within source before calculating population means/CIs.
    numeric=["pred_speed_m_s","reference_speed_m_s","baseline_speed_error_m_s","absolute_speed_error_m_s","net_displacement_error_m","baseline_net_displacement_error_m","coherent_amplitude_m_s","reference_coherent_amplitude_m_s","variation_amplitude_m_s","reference_variation_amplitude_m_s","path_length_m","reference_path_length_m","block_acceleration_m_s2","vertical_speed_m_s","selected_support_height_m","grounded_fraction_at_existing_tolerance"]
    for r in blocks:
        r["replicate"]=int(r["replicate"]);r["source_id"]=int(r["source_id"]);r["foot"]=int(r["foot"]);r["diffusion_replica"]=int(r["diffusion_replica"]);r["edges"]=int(r["edges"]);r["precision"]=int(r["precision"])
        for k in numeric:r[k]=float(r[k]) if r.get(k) not in (None,"") else math.nan
        ref=r["reference_speed_m_s"];baseerr=r["baseline_speed_error_m_s"];cat=r["category_fixed_from_preupdate"]
        r["baseline_speed_m_s"]=ref-baseerr if cat=="underpredicted" else (ref+baseerr if cat=="overpredicted" else math.nan)
        r["speed_error_improvement_m_s"]=baseerr-r["absolute_speed_error_m_s"]
        r["became_more_incorrect"]=r["speed_error_improvement_m_s"]<0
        r["overshoots_from_underpredicted"]=str(r.get("overshoots_from_underpredicted","False")).lower()=="true"
        r["accelerates_further_when_overpredicted"]=str(r.get("accelerates_further_when_overpredicted","False")).lower()=="true"

    groups=defaultdict(list)
    for r in blocks:
        if r["family"] not in ("AIR","SLIDE") or r["category_fixed_from_preupdate"] not in ("underpredicted","overpredicted","near_stationary"):continue
        key=(r["split"],r["replicate"],r["source_id"],r["family"],r["category_fixed_from_preupdate"],r["arm"],r["precision"])
        groups[key].append(r)
    source_rows=[]
    for key,rs in groups.items():
        z={"split":key[0],"replicate":key[1],"source_id":key[2],"family":key[3],"category":key[4],"arm":key[5],"precision":key[6],"blocks":len(rs),"edges":sum(x["edges"] for x in rs)}
        for col in ("baseline_speed_error_m_s","absolute_speed_error_m_s","speed_error_improvement_m_s","net_displacement_error_m","baseline_net_displacement_error_m","coherent_amplitude_m_s","variation_amplitude_m_s","path_length_m","block_acceleration_m_s2","vertical_speed_m_s","selected_support_height_m","grounded_fraction_at_existing_tolerance"):
            vals=[x[col] for x in rs if math.isfinite(x[col])];z[col]=float(np.mean(vals)) if vals else None
        z["fraction_blocks_improved"]=float(np.mean([x["speed_error_improvement_m_s"]>0 for x in rs]))
        z["fraction_blocks_worsened"]=float(np.mean([x["speed_error_improvement_m_s"]<0 for x in rs]))
        z["fraction_blocks_overshooting"]=float(np.mean([x["overshoots_from_underpredicted"] for x in rs]))
        z["fraction_blocks_accelerating_when_overpredicted"]=float(np.mean([x["accelerates_further_when_overpredicted"] for x in rs]))
        source_rows.append(z)

    # Source-balanced raw direction table, separately for auxiliary and complete objective.
    dir_groups=defaultdict(list)
    for r in directions:
        key=(r["split"],int(r["replicate"]),int(r["source_id"]),r["family"],r["fixed_category"],r["arm"],int(r["precision"]))
        dir_groups[key].append(r)
    dir_source=[]
    for key,rs in dir_groups.items():
        qa=[float(x["Q_aux"]) for x in rs];qf=[float(x["Q_full"]) for x in rs]
        dir_source.append({"split":key[0],"replicate":key[1],"source_id":key[2],"family":key[3],"category":key[4],"arm":key[5],"precision":key[6],"feet":len(rs),"aux_correct_fraction":float(np.mean(np.asarray(qa)>0)),"full_correct_fraction":float(np.mean(np.asarray(qf)>0)),"mean_Q_aux":float(np.mean(qa)),"mean_Q_full":float(np.mean(qf))})
    dir_summary=[]
    for split in ("train","val"):
      for arm in ("A_native","B_balanced_R2","C_PCGrad_native","D_balanced_PCGrad"):
       for prec in (1,4,16,64):
        for fam,cat in (("AIR","underpredicted"),("AIR","overpredicted"),("SLIDE","underpredicted"),("SLIDE","overpredicted")):
         rr=[x for x in dir_source if x["split"]==split and x["arm"]==arm and x["precision"]==prec and x["family"]==fam and x["category"]==cat]
         for field in ("aux_correct_fraction","full_correct_fraction","mean_Q_aux","mean_Q_full"):
          vals=[x[field] for x in rr];m,lo,hi=boot(vals,seed=3000+prec)
          dir_summary.append({"split":split,"arm":arm,"precision":prec,"family":fam,"category":cat,"measure":field,"sources":len(vals),"mean":m,"ci95_low":lo,"ci95_high":hi})

    # Source-balanced outcome table and paired source bootstrap versus base-only and native C2.
    summary=[]; paired=[]
    for split in ("train","val"):
      for family in ("AIR","SLIDE"):
       for cat in ("underpredicted","overpredicted","near_stationary"):
        subset=[r for r in source_rows if r["split"]==split and r["family"]==family and r["category"]==cat]
        for arm in ("base_only","A_native","B_balanced_R2","C_PCGrad_native","D_balanced_PCGrad"):
         precs=(0,) if arm=="base_only" else (1,4,16,64)
         for prec in precs:
          cur=[r for r in subset if r["arm"]==arm and r["precision"]==prec]
          vals=[r["speed_error_improvement_m_s"] for r in cur]
          m,lo,hi=boot(vals,seed=1000+prec+len(family)+len(cat))
          summary.append({"split":split,"family":family,"category":cat,"arm":arm,"precision":prec,"sources":len(vals),"mean_speed_error_improvement_m_s":m,"ci95_low":lo,"ci95_high":hi,"median_speed_error_improvement_m_s":float(np.median(vals)) if vals else None,"fraction_source_mean_improved":float(np.mean(np.asarray(vals)>0)) if vals else None,"fraction_blocks_improved":float(np.mean([r["fraction_blocks_improved"] for r in cur])) if cur else None})
          if arm in ("B_balanced_R2","C_PCGrad_native","D_balanced_PCGrad"):
           controls={r["source_id"]:r["speed_error_improvement_m_s"] for r in subset if r["arm"]=="base_only" and r["precision"]==0}
           natives={r["source_id"]:r["speed_error_improvement_m_s"] for r in subset if r["arm"]=="A_native" and r["precision"]==prec}
           for refname,ref in (("base_only",controls),("A_native_same_precision",natives)):
            ds=[r["speed_error_improvement_m_s"]-ref[r["source_id"]] for r in cur if r["source_id"] in ref]
            dm,dl,dh=boot(ds,seed=2000+prec)
            paired.append({"split":split,"family":family,"category":cat,"arm":arm,"precision":prec,"reference":refname,"paired_sources":len(ds),"mean_error_improvement_difference_m_s":dm,"ci95_low":dl,"ci95_high":dh})

    # Rescue/regression counts against native C2 at matched precision.
    rescue=[]
    for split in ("train","val"):
      for family in ("AIR","SLIDE"):
       for cat in ("underpredicted","overpredicted"):
        for arm in ("B_balanced_R2","C_PCGrad_native","D_balanced_PCGrad"):
         for prec in (1,4,16,64):
          d={(r["source_id"]):r["speed_error_improvement_m_s"] for r in source_rows if r["split"]==split and r["family"]==family and r["category"]==cat and r["arm"]==arm and r["precision"]==prec}
          a={(r["source_id"]):r["speed_error_improvement_m_s"] for r in source_rows if r["split"]==split and r["family"]==family and r["category"]==cat and r["arm"]=="A_native" and r["precision"]==prec}
          pairs=[(a[s],d[s]) for s in a.keys()&d.keys()]
          rescue.append({"split":split,"family":family,"category":cat,"arm":arm,"precision":prec,"paired_sources":len(pairs),"native_failures_rescued":sum(x<=0 and y>0 for x,y in pairs),"native_failures":sum(x<=0 for x,y in pairs),"native_successes_broken":sum(x>0 and y<=0 for x,y in pairs),"native_successes":sum(x>0 for x,y in pairs),"candidate_mean_minus_native_m_s":float(np.mean([y-x for x,y in pairs])) if pairs else None})

    # Exact updates and scalar collateral, one row per batch/arm/precision.
    update_summary=[]
    for r in updates:
        mr=json.loads(r.get("motion_metrics_delta") or "{}")
        z={"replicate":int(r["replicate"]),"split":r["split"],"arm":r["arm"],"precision":int(r["precision"]),"preclip_norm":float(r["gradient_norm_preclip"]),"clip_factor":float(r["clip_factor"]),"update_norm":float(r["adamw_displacement_norm"]),"update_cosine_vs_base":float(r["update_cosine_vs_base"]) if r["update_cosine_vs_base"] else None,"relative_update_difference_vs_base":float(r["relative_update_difference_vs_base"]) if r["relative_update_difference_vs_base"] else 0.,"actual_reconstruction_change":float(r["actual_reconstruction_change"]),"actual_STICK_loss_change":float(r["actual_STICK_loss_change"]),"actual_base_objective_change":float(r["actual_base_objective_change"]),"actual_C2_AIR_change":float(r["actual_C2_AIR_change"]),"actual_C2_SLIDE_change":float(r["actual_C2_SLIDE_change"]),"first_order_reconstruction_change":float(r["first_order_reconstruction_change"]),"first_order_STICK_change":float(r["first_order_STICK_change"])}
        for key,value in mr.items():z["delta_"+key]=value
        update_summary.append(z)

    normmatched_summary=[]
    for key,vals in normmatched.items():
        qa=np.asarray([v[0] for v in vals]);qf=np.asarray([v[1] for v in vals]);ratios=[v[2] for v in vals]
        normmatched_summary.append({"split":key[0],"arm":key[1],"precision":key[2],"family":key[3],"category":key[4],"targets":len(vals),"aux_norm_ratio_vs_native_mean":float(np.mean(ratios)),"aux_correct_fraction":float(np.mean(qa>0)),"full_correct_fraction":float(np.mean(qf>0)),"mean_Q_aux":float(qa.mean()),"mean_Q_full":float(qf.mean())})

    RESULTS.mkdir(parents=True,exist_ok=True)
    write(RESULTS/"source_block_outcomes.csv",source_rows)
    write(RESULTS/"source_balanced_speed_summary.csv",summary)
    write(RESULTS/"source_direction_summary.csv",dir_summary)
    write(RESULTS/"source_direction_by_source.csv",dir_source)
    write(RESULTS/"paired_speed_comparisons.csv",paired)
    write(RESULTS/"adamw_updates_summary.csv",update_summary)
    write(RESULTS/"group_conflicts.csv",gram_rows)
    write(RESULTS/"projection_alignment.csv",align_rows)
    write(RESULTS/"pcgrad_order_sensitivity.csv",order_rows)
    write(RESULTS/"rescue_regression.csv",rescue)
    write(RESULTS/"coverage.csv",coverage)
    write(RESULTS/"norm_matched_directions.csv",normmatched_summary)
    (RESULTS/"r2_independent_verification.json").write_text(json.dumps(r2,indent=2)+"\n")
    print(json.dumps({"target_rows":len(directions),"block_rows":len(blocks),"update_rows":len(updates),"r2":r2,"summary_rows":len(summary),"paired_rows":len(paired)},indent=2))

if __name__=="__main__":main()
