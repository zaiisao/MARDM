"""Two-way plan/seed bootstrap of the existing corrected panel evaluator rows."""
import csv, itertools, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"research/temporal-denoiser-c2/results/prescribed"
OUT=ROOT/"research/temporal-denoiser-c2/results/paired_panel_comparisons.csv"
BOOT=2000
PHYSICAL=("mean_horizontal_support_or_ankle_speed_m_s","median_horizontal_support_or_ankle_speed_m_s",
 "mean_abs_vertical_speed_m_s","mean_height_m","grounded_fraction","airborne_fraction",
 "penetration_fraction","max_penetration_m","net_support_displacement_m","accumulated_support_path_m",
 "grounded_support_horizontal_speed_m_s","above_tolerance_support_horizontal_speed_m_s",
 "grounded_support_abs_vertical_speed_m_s","root_horizontal_speed_m_s","root_travel_m",
 "mean_nonfoot_joint_speed_m_s","root_relative_joint_speed_m_s","mean_root_relative_joint_range_m")
RECOVERY=("accuracy","balanced_accuracy_supported","macro_f1_supported","mean_prescribed_probability",
 "marginal_nll","brier")

def read_panel():
    rows=[];events=[];ids=[]
    for path in DATA.glob("step_*/arm_*/*/per_motion.csv"):
        with path.open() as f:
            for r in csv.DictReader(f):
                r["arm"]=path.parents[1].name.replace("arm_","");r["step"]=int(path.parents[2].name.split("_")[1]);r["weights"]=path.parents[0].name
                r["source_plan"]=r.get("plan");rows.append(r)
    for path in DATA.glob("step_*/arm_*/*/events.csv"):
        with path.open() as f:
            for r in csv.DictReader(f):
                r["arm"]=path.parents[1].name.replace("arm_","");r["step"]=int(path.parents[2].name.split("_")[1]);r["weights"]=path.parents[0].name
                r["source_plan"]=r.get("plan");r["family"]=family_of(r.get("plan",""));events.append(r)
    for path in DATA.glob("step_*/arm_*/*/plan_identification.csv"):
        with path.open() as f:
            for r in csv.DictReader(f):
                r["arm"]=path.parents[1].name.replace("arm_","");r["step"]=int(path.parents[2].name.split("_")[1]);r["weights"]=path.parents[0].name
                r["source_plan"]=r.get("plan");ids.append(r)
    return rows,events,ids

def family_of(plan):
    for family,members in (("LIFT",("02_lift_left_early","03_lift_right_early","04_lift_left_late","05_lift_right_late")),
        ("ALTERNATE",("06_alternate_left_first","07_alternate_right_first")),
        ("SLIDE",("08_slide_left","09_slide_right","10_slide_left_delayed")),
        ("TOE",("12_left_toe_support","13_right_toe_support")),
        ("WALK",("15_walk_left_first","16_walk_right_first"))):
        if plan in members:return family
    return {"01_stand":"STAND","11_rise_onto_forefeet":"SUPPORT_REGION","14_jump":"JUMP"}.get(plan,"OTHER")

def numeric(v):
    try:
        x=float(v)
        return x if np.isfinite(x) else None
    except (TypeError,ValueError):return None

def bootstrap_grid(grid,plans,seeds,rng):
    mat=np.asarray([[grid.get((p,s),np.nan) for s in seeds] for p in plans],dtype=np.float64)
    valid=np.isfinite(mat)
    if not valid.any():return None,None
    pi=rng.integers(0,len(plans),(BOOT,len(plans)))
    si=rng.integers(0,len(seeds),(BOOT,len(seeds)))
    take=mat[pi[:,:,None],si[:,None,:]]
    finite=np.isfinite(take);counts=finite.sum(axis=(1,2))
    samples=np.divide(np.nansum(take,axis=(1,2)),counts,
                      out=np.full(BOOT,np.nan),where=counts>0)
    return tuple(map(float,np.nanquantile(samples,[.025,.975])))

def compare_table(records,kind,dimension_keys,metric_names,comparisons):
    out=[];rng=np.random.default_rng(3407);index={}
    # Build arm/step/weight lookup tables once. Repeatedly scanning all per-foot
    # rows for each metric made the full panel needlessly quadratic.
    for r in records:
        dims=tuple(r.get(k) for k in dimension_keys)
        arm_key=(r["arm"],int(r["step"]),r["weights"])
        sample_key=(r.get("source_plan",r.get("plan")),int(r["seed"]))
        for metric in metric_names:
            group=index.setdefault(dims,{}).setdefault(arm_key,{}).setdefault(metric,{})
            group[sample_key]=numeric(r.get(metric))
    for dims,arms in sorted(index.items(),key=lambda x:str(x[0])):
        for metric in metric_names:
          for ref_arm,ref_step,cmp_arm,cmp_step,weight in comparisons:
            ref=arms.get((ref_arm,ref_step,weight),{}).get(metric,{})
            cmp=arms.get((cmp_arm,cmp_step,weight),{}).get(metric,{})
            common=sorted(set(ref)&set(cmp));common=[k for k in common if ref[k] is not None and cmp[k] is not None]
            if not common:continue
            diffs={k:cmp[k]-ref[k] for k in common};plans=sorted({k[0] for k in common});seeds=sorted({k[1] for k in common})
            # Per-plan rows are kept for descriptive inspection. Bootstrap only
            # the family and ALL-plan aggregates, where plans are independent
            # clusters and the resampling reflects the study design.
            ci=bootstrap_grid(diffs,plans,seeds,rng) if dims[1]=="ALL" and len(common)>1 else (None,None)
            vals_ref=np.asarray([ref[k] for k in common]);vals_cmp=np.asarray([cmp[k] for k in common]);dd=np.asarray([diffs[k] for k in common])
            rec={"kind":kind,"comparison":f"{cmp_arm}_{cmp_step}-{ref_arm}_{ref_step}","weights":weight,
                **dict(zip(dimension_keys,dims)),"metric":metric,"matched_plan_seed":len(common),
                "reference_mean":float(vals_ref.mean()),"comparison_mean":float(vals_cmp.mean()),
                "difference":float(dd.mean()),"relative_percent":float(100*dd.mean()/vals_ref.mean()) if abs(vals_ref.mean())>1e-12 else None,
                "CI_low":ci[0],"CI_high":ci[1]}
            out.append(rec)
    return out

def main():
    rows,events,ids=read_panel()
    if not rows:raise RuntimeError(f"no evaluated panels under {DATA}")
    comparisons=[]
    for step in (2025,2050,2100):
        for arm in "ABC":comparisons.append(("BASE",2000,arm,step,"raw"))
        comparisons.extend([( "A",step,"B",step,"raw"),("A",step,"C",step,"raw"),("B",step,"C",step,"raw")])
    out=[]
    def expanded(records):
        result=[]
        for r in records:
            base={**r,"source_plan":r.get("plan")}
            # Per-plan values remain in per_motion.csv. The paired table is
            # intentionally compact: one row per family aggregate and one for
            # the complete panel.
            result.append({**base,"plan":"ALL"})
            result.append({**base,"family":"ALL","plan":"ALL"})
        return result
    phys=[r for r in rows if r.get("readout")=="physical" and r.get("level") in ("STICK","SLIDE","AIR","ROOT")]
    out+=compare_table(expanded(phys),"physical",("family","plan","readout","level","scope","foot"),PHYSICAL,comparisons)
    rec=[r for r in rows if r.get("readout") in ("P1","P2")]
    out+=compare_table(expanded(rec),"contact_recovery",("family","plan","readout","level","scope","foot"),RECOVERY,comparisons)
    out+=compare_table(expanded(events),"events",("family","plan","readout","event_class","foot"),
        ("event_f1_1f","event_f1_2f","event_f1_4f","onset_abs_error_frames","release_signed_error_frames","duration_error_frames"),comparisons)
    out+=compare_table(expanded(ids),"plan_identification",("family","plan","readout"),
        ("correct_top1","mrr","margin","tie"),comparisons)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open("w",newline="") as f:
        keys=list(dict.fromkeys(k for r in out for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(out)
    print(f"paired rows={len(out)} output={OUT}")

if __name__=="__main__":main()
