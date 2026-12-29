"""Aggregate source/batch-level frozen replay CSVs; no frame-level pseudoreplication."""
import argparse,csv,json,math,random,statistics
from collections import defaultdict
from pathlib import Path
import numpy as np

def read_csv(p):
    with Path(p).open(newline="") as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    if not rows:return
    with Path(p).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def fnum(x):
    try:return float(x) if x not in (None,"") else None
    except:return None
def avg_ci(vals):
    vals=np.asarray([q for q in vals if q is not None and math.isfinite(q)],dtype=float)
    n=len(vals)
    if not n:return {"n":0,"mean":None,"ci_low":None,"ci_high":None}
    m=float(vals.mean())
    if n<2:return {"n":n,"mean":m,"ci_low":None,"ci_high":None}
    t={2:12.706,3:4.303,4:3.182,5:2.776}.get(n,1.96)
    h=t*float(vals.std(ddof=1))/math.sqrt(n)
    return {"n":n,"mean":m,"ci_low":m-h,"ci_high":m+h}
def source_boot(vals,seed=4318,nboot=3000):
    vals=np.asarray([q for q in vals if q is not None and math.isfinite(q)],dtype=float)
    n=len(vals)
    if not n:return {"n_sources":0,"mean":None,"ci_low":None,"ci_high":None}
    if n==1:return {"n_sources":1,"mean":float(vals.mean()),"ci_low":None,"ci_high":None}
    rng=np.random.default_rng(seed); ix=rng.integers(0,n,size=(nboot,n)); samples=vals[ix].mean(axis=1)
    return {"n_sources":n,"mean":float(vals.mean()),"ci_low":float(np.quantile(samples,.025)),"ci_high":float(np.quantile(samples,.975))}
def group(rows,keys):
    out=defaultdict(list)
    for r in rows:out[tuple(r.get(k,"") for k in keys)].append(r)
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=Path("/disk2/janine/mardm_frozen_velocity_counterbalance/replay"));ap.add_argument("--out",type=Path,default=Path("research/frozen-velocity-counterbalance/results"));a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    completed=[]; metas={}; grads=[];adams=[];align=[];prefs=[];stress=[];select=[];foot_align=[]
    for rep in range(4):
        done=json.loads((a.root/f"complete_{rep}.json").read_text());completed.append(done);meta=json.loads((a.root/f"sources_{rep}.json").read_text());metas[rep]=meta
        batch=len(meta["source_indices"])
        for row in read_csv(a.root/f"gradients_{rep}.csv"):
            row["split"]=meta["split"]
            for k in ("objective_value","gradient_norm","relative_norm_vs_B","cosine_reconstruction","cosine_STICK","cosine_B"):row[k]=fnum(row[k])
            row["parameter_groups"]=json.loads(row["parameter_groups"])
            row["physical_terms"]=json.loads(row["physical_terms"])
            grads.append(row)
        for row in read_csv(a.root/f"adamw_motion_{rep}.csv"):
            row["split"]=meta["split"]
            for k in ("sd_ratio","gradient_norm_preclip","gradient_clip_scale","gradient_norm_postclip","adamw_displacement_norm","relative_displacement_change_vs_B","relative_update_vector_difference_vs_B","cosine_displacement_vs_B","reconstruction_loss_first_order_change","STICK_loss_first_order_change","AIR_preservation_first_order_change","SLIDE_preservation_first_order_change"):row[k]=fnum(row.get(k))
            for key in ("motion_metrics_before","motion_metrics_after","motion_metrics_delta"):
                if row.get(key):row[key]=json.loads(row[key])
            adams.append(row)
        for row in read_csv(a.root/f"alignment_{rep}.csv"):
            row["split"]=meta["split"]
            for k in row:
                if k not in ("condition","reference","replicate","split","state","eligible_sources","eligible_edges","timing_episodes"):row[k]=fnum(row[k])
            align.append(row)
        foot_path=a.root/f"alignment_by_foot_family_{rep}.csv"
        if foot_path.exists():
            for row in read_csv(foot_path):
                for k in ("replicate","source_id","state","foot","source_count","edge_count","timing_episodes"):row[k]=int(row[k])
                for k in ("reference_speed_m_s","predicted_speed_m_s","vector_error_m_s","magnitude_error_m_s","direction_cosine","nearzero_reference_fraction","nearzero_prediction_fraction","edge_any_predicted_token_fraction","edge_fully_visible_context_fraction","median_best_speed_lag_frames"):row[k]=fnum(row.get(k))
                foot_align.append(row)
        for filename,target in ((f"block_preferences_{rep}.csv",prefs),(f"stress_{rep}.csv",stress),(f"selectivity_{rep}.csv",select)):
            for row in read_csv(a.root/filename):
                row["split"]=meta["split"]
                if "block_preferences" in filename:
                    row["batch_item_replica"]=int(row["batch_item_replica"])
                    row["source_id"]=int(meta["source_indices"][int(row["batch_item_replica"])%batch])
                    for k in ("scale_derivative","preferred_scale","C2_scale_derivative","C2_preferred_scale","reference_speed_mean","predicted_speed_mean"):row[k]=fnum(row[k])
                    for k in ("amplitude_underprediction","C1_acceleration_incentive","C2_acceleration_incentive","incorrect_C1_slowing_pressure","incorrect_C2_slowing_pressure"):row[k]=row[k].lower()=="true"
                if "stress" in filename:
                    row["batch_item_replica"]=int(row["batch_item_replica"])
                    row["source_id"]=int(meta["source_indices"][int(row["batch_item_replica"])%batch])
                    for k in ("reference_speed_m_s","predicted_speed_m_s","C1_scale_derivative","C2_scale_derivative","C1_preferred_scale","C2_preferred_scale"):row[k]=fnum(row[k])
                    for k in ("underpredicted_amplitude","C1_acceleration_when_slow","C2_acceleration_when_slow","C1_incorrect_slowing_when_slow","C2_incorrect_slowing_when_slow"):row[k]=row[k].lower()=="true"
                if "selectivity" in filename:
                    for k in ("selective_score","all_velocity_score","selective_minus_all"):row[k]=fnum(row[k])
                    row["prefers_selective_stick_correction"]=row["prefers_selective_stick_correction"].lower()=="true"
                target.append(row)
    if not all(q.get("model_digest_unchanged") and q.get("optimizer_state_unchanged") for q in completed):raise RuntimeError(f"frozen state restoration failed: {completed}")
    rho1_paths=[a.root/f"rho1_corrected_{i}.csv" for i in range(4)]
    rho1_done=all(p.exists() for p in rho1_paths)
    if rho1_done:
        grads=[r for r in grads if r["objective"]!="C1_rho1"]
        adams=[r for r in adams if r["candidate"]!="C1_rho1"]
    (a.out/"worker_completion.json").write_text(json.dumps(completed,indent=2)+"\n")
    write_csv(a.out/"per_batch_gradients.csv",[{k:v for k,v in r.items() if k not in ("parameter_groups","physical_terms")} for r in grads])
    grad_summary=[]
    gkeys=("split","condition","objective")
    for key,rr in group(grads,gkeys).items():
        split,cond,obj=key
        row={"split":split,"condition":cond,"objective":obj}
        for k in ("gradient_norm","relative_norm_vs_B","cosine_reconstruction","cosine_STICK","cosine_B"):
            s=avg_ci([r[k] for r in rr]);row.update({k:s["mean"],k+"_ci_low":s["ci_low"],k+"_ci_high":s["ci_high"]})
        row["n_batches"]=len(rr)
        # Parameter-group means are kept in a parallel compact table.
        grad_summary.append(row)
    write_csv(a.out/"gradient_summary.csv",grad_summary)
    group_summary=[]
    for r in grads:
        if r["objective"] not in ("B","C1","C1_rho1","C2","AIR_preservation","SLIDE_preservation","preservation_combined","S","R"):continue
        for name,q in r["parameter_groups"].items():group_summary.append({"split":r["split"],"condition":r["condition"],"replicate":r["replicate"],"objective":r["objective"],"parameter_group":name,**q})
    write_csv(a.out/"gradient_parameter_groups.csv",group_summary)
    # Paired source-level block directional correctness; each source contributes once per state/condition.
    source_rows=[]
    for key,rr in group(prefs,("split","condition","state","rho","source_id")).items():
        split,cond,state,rho,sid=key
        source_rows.append({"split":split,"condition":cond,"state":state,"rho":rho,"source_id":sid,"blocks":len(rr),"slow_fraction":float(np.mean([q["amplitude_underprediction"] for q in rr])),"C1_accel_when_slow":float(np.mean([q["C1_acceleration_incentive"] for q in rr if q["amplitude_underprediction"]])) if any(q["amplitude_underprediction"] for q in rr) else None,"C2_accel_when_slow":float(np.mean([q["C2_acceleration_incentive"] for q in rr if q["amplitude_underprediction"]])) if any(q["amplitude_underprediction"] for q in rr) else None,"C1_decel_when_fast":float(np.mean([q["scale_derivative"]>0 for q in rr if not q["amplitude_underprediction"]])) if any(not q["amplitude_underprediction"] for q in rr) else None,"C2_decel_when_fast":float(np.mean([q["C2_scale_derivative"]>0 for q in rr if not q["amplitude_underprediction"]])) if any(not q["amplitude_underprediction"] for q in rr) else None,"C1_incorrect_slowing":float(np.mean([q["incorrect_C1_slowing_pressure"] for q in rr if q["amplitude_underprediction"]])) if any(q["amplitude_underprediction"] for q in rr) else None,"C2_incorrect_slowing":float(np.mean([q["incorrect_C2_slowing_pressure"] for q in rr if q["amplitude_underprediction"]])) if any(q["amplitude_underprediction"] for q in rr) else None,"C1_preferred_scale":float(np.nanmean([q["preferred_scale"] for q in rr if q["preferred_scale"] is not None])) if any(q["preferred_scale"] is not None for q in rr) else None,"C2_preferred_scale":float(np.nanmean([q["C2_preferred_scale"] for q in rr if q["C2_preferred_scale"] is not None])) if any(q["C2_preferred_scale"] is not None for q in rr) else None,"degenerate_C1_count":sum(q["preferred_scale"] is None for q in rr),"degenerate_C2_count":sum(q["C2_preferred_scale"] is None for q in rr)})
    write_csv(a.out/"directional_source_rows.csv",source_rows)
    directional=[]
    for key,rr in group(source_rows,("split","condition","state","rho")).items():
        split,cond,state,rho=key; row={"split":split,"condition":cond,"state":state,"rho":rho}
        for metric in ("slow_fraction","C1_accel_when_slow","C2_accel_when_slow","C1_decel_when_fast","C2_decel_when_fast","C1_incorrect_slowing","C2_incorrect_slowing","C1_preferred_scale","C2_preferred_scale"):
            s=source_boot([q[metric] for q in rr],seed=4300+int(state)*31+int(float(rho)*100))
            row.update({metric:s["mean"],metric+"_ci_low":s["ci_low"],metric+"_ci_high":s["ci_high"]})
        row["n_sources"]=len(rr);row["degenerate_C1_blocks"]=sum(q["degenerate_C1_count"] for q in rr);row["degenerate_C2_blocks"]=sum(q["degenerate_C2_count"] for q in rr)
        directional.append(row)
    write_csv(a.out/"directional_summary.csv",directional)
    stress_summary=[];stress_source_rows=[]
    for key,rr in group(stress,("split","condition","state","stress","source_id")).items():
        split,cond,state,name,sid=key;slow=[q for q in rr if q["underpredicted_amplitude"]]
        stress_source_rows.append({"split":split,"condition":cond,"state":state,"stress":name,"source_id":sid,"blocks":len(rr),
          "slow_fraction":float(np.mean([q["underpredicted_amplitude"] for q in rr])),
          "C1_acceleration_when_slow":float(np.mean([q["C1_acceleration_when_slow"] for q in slow])) if slow else None,
          "C2_acceleration_when_slow":float(np.mean([q["C2_acceleration_when_slow"] for q in slow])) if slow else None,
          "C1_incorrect_slowing_when_slow":float(np.mean([q["C1_incorrect_slowing_when_slow"] for q in slow])) if slow else None,
          "C2_incorrect_slowing_when_slow":float(np.mean([q["C2_incorrect_slowing_when_slow"] for q in slow])) if slow else None})
    write_csv(a.out/"timing_stress_source_rows.csv",stress_source_rows)
    for key,rr in group(stress_source_rows,("split","condition","state","stress")).items():
        split,cond,state,name=key;row={"split":split,"condition":cond,"state":state,"stress":name,"n_sources":len(rr),"n_blocks":sum(q["blocks"] for q in rr)}
        for metric in ("slow_fraction","C1_acceleration_when_slow","C2_acceleration_when_slow","C1_incorrect_slowing_when_slow","C2_incorrect_slowing_when_slow"):
            s=source_boot([q[metric] for q in rr],seed=8200+int(state)*71+len(name))
            row[metric]=s["mean"];row[metric+"_ci_low"]=s["ci_low"];row[metric+"_ci_high"]=s["ci_high"]
        stress_summary.append(row)
    write_csv(a.out/"timing_stress_summary.csv",stress_summary)
    select_summary=[]
    for key,rr in group(select,("split","condition","candidate")).items():
        split,cond,cand=key; vals=[float(q["prefers_selective_stick_correction"]) for q in rr]
        select_summary.append({"split":split,"condition":cond,"candidate":cand,"n_batches":len(rr),"fraction_preferring_selective":float(np.mean(vals)),"mean_selective_minus_all_score":float(np.mean([q["selective_minus_all"] for q in rr]))})
    write_csv(a.out/"selectivity_summary.csv",select_summary)
    # Batch-level paired t intervals for AdamW displacement and actual same-draw finite motion changes.
    adam_summary=[];motion_summary=[]
    scalar_adam=("gradient_norm_preclip","gradient_clip_scale","adamw_displacement_norm","relative_displacement_change_vs_B","relative_update_vector_difference_vs_B","cosine_displacement_vs_B","reconstruction_loss_first_order_change","STICK_loss_first_order_change","AIR_preservation_first_order_change","SLIDE_preservation_first_order_change")
    for key,rr in group(adams,("split","condition","candidate","sd_ratio")).items():
        split,cond,cand,ratio=key;row={"split":split,"condition":cond,"candidate":cand,"sd_ratio":ratio,"n_batches":len(rr)}
        for m in scalar_adam:
            s=avg_ci([r[m] for r in rr]);row.update({m:s["mean"],m+"_ci_low":s["ci_low"],m+"_ci_high":s["ci_high"]})
        adam_summary.append(row)
        if fnum(ratio)==1.0:
            keys=sorted(set(k for q in rr for k in (q.get("motion_metrics_delta") or {})))
            for m in keys:
                s=avg_ci([(q.get("motion_metrics_delta") or {}).get(m) for q in rr]);motion_summary.append({"split":split,"condition":cond,"candidate":cand,"metric":m,"n_batches":s["n"],"mean_change":s["mean"],"ci_low":s["ci_low"],"ci_high":s["ci_high"]})
    write_csv(a.out/"adamw_summary.csv",adam_summary);write_csv(a.out/"motion_update_summary.csv",motion_summary)
    if rho1_done:
        rho1=[]
        for path in rho1_paths:
            for row in read_csv(path):
                for k in ("replicate","sd_ratio","n_blocks"):row[k]=int(row[k]) if k!="sd_ratio" else fnum(row[k])
                for k in ("reconstruction","physical_B","added_rho1","total","gradient_norm","relative_gradient_norm_vs_B","cosine_gradient_vs_B","cosine_gradient_reconstruction","cosine_gradient_STICK","gradient_norm_preclip","gradient_clip_scale","adamw_displacement_norm","relative_displacement_change_vs_B","relative_update_vector_difference_vs_B","cosine_displacement_vs_B","first_order_reconstruction","first_order_STICK"):row[k]=fnum(row.get(k))
                row["parameter_groups"]=json.loads(row.get("parameter_groups") or "{}")
                row["motion_metrics_delta"]=json.loads(row["motion_metrics_delta"]) if row.get("motion_metrics_delta") else None
                rho1.append(row)
        write_csv(a.out/"rho1_corrected_per_batch.csv",[{k:v for k,v in r.items() if k!="motion_metrics_delta"} for r in rho1])
        rho1_summary=[]
        for key,rr in group(rho1,("split","condition","candidate","sd_ratio")).items():
            split,cond,cand,ratio=key;row={"split":split,"condition":cond,"candidate":cand,"sd_ratio":ratio,"n_batches":len(rr)}
            for m in ("n_blocks","gradient_norm","relative_gradient_norm_vs_B","cosine_gradient_vs_B","cosine_gradient_reconstruction","cosine_gradient_STICK","gradient_norm_preclip","gradient_clip_scale","adamw_displacement_norm","relative_displacement_change_vs_B","relative_update_vector_difference_vs_B","cosine_displacement_vs_B","first_order_reconstruction","first_order_STICK","added_rho1"):
                s=avg_ci([r.get(m) for r in rr]);row[m]=s["mean"];row[m+"_ci_low"]=s["ci_low"];row[m+"_ci_high"]=s["ci_high"]
            rho1_summary.append(row)
        write_csv(a.out/"rho1_corrected_summary.csv",rho1_summary)
        corrected_groups=[]
        for row in rho1:
            if row["candidate"]!="C1_rho1":continue
            for name,value in row["parameter_groups"].items():
                corrected_groups.append({"split":row["split"],"condition":row["condition"],"replicate":row["replicate"],"objective":"C1_rho1","parameter_group":name,**value})
        write_csv(a.out/"rho1_corrected_parameter_groups.csv",corrected_groups)
        rho1_motion=[]
        paired=group([r for r in rho1 if fnum(r["sd_ratio"])==1.0],("split","condition","replicate","candidate"))
        by_rep={(k[0],k[1],k[2],k[3]):v[0] for k,v in paired.items()}
        for split,cond in sorted({(r["split"],r["condition"]) for r in rho1}):
            for metric in sorted(set(k for r in rho1 if r["split"]==split and r["condition"]==cond for k in ((r.get("motion_metrics_delta") or {}).keys()))):
                for cand in ("B","C1_rho1"):
                    vals=[]
                    for rep in range(4):
                        row=by_rep.get((split,cond,rep,cand))
                        if row and row.get("motion_metrics_delta") and row["motion_metrics_delta"].get(metric) is not None:vals.append(float(row["motion_metrics_delta"][metric]))
                    s=avg_ci(vals);rho1_motion.append({"split":split,"condition":cond,"candidate":cand,"metric":metric,"n_batches":s["n"],"mean_change":s["mean"],"ci_low":s["ci_low"],"ci_high":s["ci_high"]})
                diffs=[]
                for rep in range(4):
                    b0=by_rep.get((split,cond,rep,"B"));c1=by_rep.get((split,cond,rep,"C1_rho1"))
                    if b0 and c1 and b0.get("motion_metrics_delta") and c1.get("motion_metrics_delta"):
                        x=b0["motion_metrics_delta"].get(metric);y=c1["motion_metrics_delta"].get(metric)
                        if x is not None and y is not None:diffs.append(float(y)-float(x))
                s=avg_ci(diffs);rho1_motion.append({"split":split,"condition":cond,"candidate":"C1_rho1_minus_B","metric":metric,"n_batches":s["n"],"mean_change":s["mean"],"ci_low":s["ci_low"],"ci_high":s["ci_high"]})
        write_csv(a.out/"rho1_corrected_motion_summary.csv",rho1_motion)
    # Existing coarse alignment rows, then the per-foot/family source pass is appended when available.
    alignment_summary=[]
    for key,rr in group(align,("split","condition","reference","state")).items():
        split,cond,ref,state=key;row={"split":split,"condition":cond,"reference":ref,"state":state,"n_batches":len(rr),"eligible_sources":sum(int(q["eligible_sources"]) for q in rr),"eligible_edges":sum(int(q["eligible_edges"]) for q in rr)}
        for m in ("reference_speed_m_s","predicted_speed_m_s","velocity_vector_error_m_s","magnitude_error_m_s","direction_cosine","nearzero_reference_fraction","nearzero_predicted_fraction","median_best_speed_lag_frames","any_predicted_token_edge_fraction","mixed_predicted_visible_fraction","fully_visible_context_edge_fraction"):
            s=avg_ci([q.get(m) for q in rr]);row[m]=s["mean"];row[m+"_ci_low"]=s["ci_low"];row[m+"_ci_high"]=s["ci_high"]
        alignment_summary.append(row)
    write_csv(a.out/"alignment_summary.csv",alignment_summary)
    write_csv(a.out/"alignment_per_source.csv",foot_align)
    foot_summary=[]
    for key,rr in group(foot_align,("split","condition","reference","state","foot","motion_family")).items():
        split,cond,ref,state,foot,fam=key;row={"split":split,"condition":cond,"reference":ref,"state":state,"foot":foot,"motion_family":fam,"n_source_rows":len(rr),"eligible_edges":sum(q["edge_count"] for q in rr)}
        for m in ("reference_speed_m_s","predicted_speed_m_s","vector_error_m_s","magnitude_error_m_s","direction_cosine","nearzero_reference_fraction","nearzero_prediction_fraction","edge_any_predicted_token_fraction","edge_fully_visible_context_fraction","median_best_speed_lag_frames"):
            s=source_boot([q.get(m) for q in rr],seed=9100+int(state)*47+int(foot)*13)
            row[m]=s["mean"];row[m+"_ci_low"]=s["ci_low"];row[m+"_ci_high"]=s["ci_high"]
        foot_summary.append(row)
    write_csv(a.out/"alignment_by_foot_family_summary.csv",foot_summary)
    pooled_source=[]
    pooled_rows=[]
    for r in foot_align:
        if r.get("state") not in (0,2,4,6):continue
        r["state_class"]="AIR" if r["state"]==0 else "SLIDE"
    for key,rr in group([r for r in foot_align if r.get("state") in (0,2,4,6)],("split","condition","reference","state_class","source_id")).items():
        split,cond,ref,cls,sid=key;weights=np.asarray([q["edge_count"] for q in rr],dtype=float)
        row={"split":split,"condition":cond,"reference":ref,"state_class":cls,"source_id":sid,"eligible_edges":int(weights.sum())}
        for metric in ("reference_speed_m_s","predicted_speed_m_s","vector_error_m_s","magnitude_error_m_s","direction_cosine"):
            vals=np.asarray([q.get(metric) if q.get(metric) is not None else np.nan for q in rr],dtype=float);ok=np.isfinite(vals)&(weights>0)
            row[metric]=float(np.average(vals[ok],weights=weights[ok])) if ok.any() else None
        lags=[q["median_best_speed_lag_frames"] for q in rr if q.get("median_best_speed_lag_frames") is not None]
        row["median_best_speed_lag_frames"]=float(np.median(lags)) if lags else None
        pooled_source.append(row)
    write_csv(a.out/"alignment_pooled_source_rows.csv",pooled_source)
    for key,rr in group(pooled_source,("split","condition","reference","state_class")).items():
        split,cond,ref,cls=key;row={"split":split,"condition":cond,"reference":ref,"state_class":cls,"n_sources":len(rr),"eligible_edges":sum(q["eligible_edges"] for q in rr)}
        for metric in ("reference_speed_m_s","predicted_speed_m_s","vector_error_m_s","magnitude_error_m_s","direction_cosine","median_best_speed_lag_frames"):
            s=source_boot([q.get(metric) for q in rr],seed=7700+len(cond)*19+(0 if cls=="AIR" else 1))
            row[metric]=s["mean"];row[metric+"_ci_low"]=s["ci_low"];row[metric+"_ci_high"]=s["ci_high"]
        pooled_rows.append(row)
    write_csv(a.out/"alignment_state_pooled_summary.csv",pooled_rows)
    index={"source":str(a.root),"completed_workers":completed,"source_count_training":sum(len(metas[i]["source_indices"]) for i in range(3)),"source_count_validation":len(metas[3]["source_indices"]),"outputs":[p.name for p in a.out.glob("*.csv")]}
    (a.out/"summary_manifest.json").write_text(json.dumps(index,indent=2)+"\n")

if __name__=="__main__":main()
