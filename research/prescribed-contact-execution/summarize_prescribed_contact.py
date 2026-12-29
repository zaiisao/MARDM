"""CPU summary of saved prescribed-contact generations; no model is loaded."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from models.foot_contact.geometry import SLIDE, STICK, classify_contact_transitions, foot_measurements

ROOT = Path(__file__).resolve().parents[2]
PANEL = Path("/disk2/janine/mardm_prescribed_contact_physics_comparison")
OUT = ROOT / "research/prescribed-contact-physics-comparison/results"
SEEDS = tuple(range(2026122901, 2026122909))
PLANS = json.loads((ROOT / "research/prescribed-contact-execution/plan_manifest.json").read_text())["plans"]
GROUPS = json.loads((ROOT / "research/prescribed-contact-execution/plan_manifest.json").read_text())["groups"]
FAMILY = {p: family for family, members in GROUPS.items() for p in members}
FAMILY.update({"01_stand": "STAND", "11_rise_onto_forefeet": "SUPPORT_REGION", "14_jump": "JUMP"})
PAIRS = [("02_lift_left_early","03_lift_right_early"), ("04_lift_left_late","05_lift_right_late"),
         ("06_alternate_left_first","07_alternate_right_first"), ("08_slide_left","09_slide_right"),
         ("12_left_toe_support","13_right_toe_support"), ("15_walk_left_first","16_walk_right_first"),
         ("02_lift_left_early","04_lift_left_late"), ("03_lift_right_early","05_lift_right_late"),
         ("08_slide_left","10_slide_left_delayed")]


def confusion(y, pred, k):
    c = np.zeros((k, k), dtype=np.int64)
    np.add.at(c, (y.reshape(-1), pred.reshape(-1)), 1)
    return c


def class_metrics(c):
    support = c.sum(1); predicted = c.sum(0); tp = np.diag(c)
    recall = np.divide(tp, support, out=np.full(len(tp), np.nan), where=support > 0)
    precision = np.divide(tp, predicted, out=np.full(len(tp), np.nan), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.full(len(tp), np.nan), where=np.isfinite(precision + recall) & ((precision + recall) > 0))
    return {"accuracy": float(tp.sum() / max(1, c.sum())),
            "balanced_accuracy_supported": float(np.nanmean(recall)),
            "macro_f1_supported": float(np.nanmean(f1)),
            "class_support": support.tolist(), "precision": precision.tolist(),
            "recall": recall.tolist(), "f1": f1.tolist(), "confusion": c.tolist()}


def segments(mask):
    pad = np.r_[False, mask, False]
    edges = np.flatnonzero(np.diff(pad.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def event_scores(truth, pred):
    gt, pr = segments(truth), segments(pred)
    pairs = []
    for i, (a, b) in enumerate(gt):
        for j, (c, d) in enumerate(pr):
            pairs.append((abs(a-c), i, j, a, b, c, d))
    used_gt, used_pr, matches = set(), set(), []
    for onset_delta, i, j, a, b, c, d in sorted(pairs):
        if i in used_gt or j in used_pr:
            continue
        if onset_delta <= 4:
            used_gt.add(i); used_pr.add(j)
            overlap = max(0, min(b,d)-max(a,c))
            union = max(b,d)-min(a,c)
            matches.append((onset_delta, c-a, d-b, overlap/max(1,union), b-a, d-c))
    out = {"gt_events": len(gt), "pred_events": len(pr), "matched_events_4f": len(matches),
           "missing_events_4f": len(gt)-len(matches), "extra_events_4f": len(pr)-len(matches),
           "fragmentation": max(0, len(pr)-len(gt))}
    for tol in (1,2,4):
        m = sum(x[0] <= tol for x in matches)
        out[f"event_f1_{tol}f"] = 2*m/max(1,len(gt)+len(pr))
    lag_scores=[]
    for lag in range(-4,5):
        if lag < 0: a,b=truth[-lag:],pred[:len(pred)+lag]
        elif lag > 0: a,b=truth[:-lag],pred[lag:]
        else: a,b=truth,pred
        tp=int(np.sum(a&b)); lag_scores.append((2*tp/max(1,int(a.sum()+b.sum())),lag))
    best=max(lag_scores,key=lambda x:(x[0],-abs(x[1]),-x[1]))
    out["best_alignment_lag_frames"] = best[1]
    out["best_alignment_f1"] = best[0]
    for i, key in enumerate(("onset_abs_error_frames","onset_signed_error_frames","release_signed_error_frames","iou","gt_duration_frames","pred_duration_frames","duration_error_frames")):
        if i == 6:
            out[key] = float(np.mean([r[5]-r[4] for r in matches])) if matches else np.nan
            continue
        out[key] = float(np.mean([r[i] for r in matches])) if matches else np.nan
    return out


def load_motion(arm, step, plan, seed, weights):
    path = PANEL / weights / f"step_{step:04d}" / f"arm_{arm}" / plan / f"seed_{seed}.npz"
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def frame_measurements(arm, weights, plan, seed, z):
    """Compact per-frame, per-foot physical outputs with prescribed masks retained."""
    world = z["world"].astype(np.float64)
    states = z["states"].astype(np.int64)
    geom = torch.as_tensor(z["geometry"], dtype=torch.float64)
    ankle = torch.as_tensor(np.stack((world[:,7], world[:,8])), dtype=torch.float64)
    toe = torch.as_tensor(np.stack((world[:,10], world[:,11])), dtype=torch.float64)
    points, _, _ = foot_measurements(ankle, toe, geom)
    points = points.numpy()
    t = len(world)
    out = {"arm": np.full((2,t), arm, dtype="U1"),
           "weights": np.full((2,t), weights, dtype="U3"),
           "plan": np.full((2,t), plan, dtype="U32"),
           "seed": np.full((2,t), seed, dtype=np.int64),
           "foot": np.broadcast_to(np.arange(2)[:,None], (2,t)).copy(),
           "frame": np.broadcast_to(np.arange(t)[None,:], (2,t)).copy(),
           "prescribed_state": states.copy(),
           "support_clearance_m": points[:,:,:,1].min(axis=-1),
           "ankle_height_m": ankle.numpy()[...,1], "toe_height_m": toe.numpy()[...,1],
           "root_xyz_m": np.broadcast_to(world[None,:,0,:], (2,t,3)).copy(),
           "posterior_P1_state": z["posterior_learned"].argmax(-1),
           "posterior_P2_state": z["posterior_uniform"].argmax(-1)}
    velocity = np.full((2,t,3), np.nan)
    edge_state = states[:,1:]
    point_id = np.where(edge_state >= 5, 2, 1)
    side = np.arange(2)[:,None]
    frame = np.arange(t-1)[None,:]
    selected0 = points[side,frame,point_id]
    selected1 = points[side,frame+1,point_id]
    velocity[:,1:] = (selected1-selected0) * 20.0
    out["support_velocity_m_s"] = velocity
    out["support_horizontal_speed_m_s"] = np.linalg.norm(velocity[...,[0,2]], axis=-1)
    out["support_abs_vertical_speed_m_s"] = np.abs(velocity[...,1])
    out["root_horizontal_speed_m_s"] = np.r_[np.nan, np.linalg.norm(np.diff(world[:,0][:,[0,2]], axis=0),axis=-1)*20.0]
    root_velocity = np.full((t,3), np.nan)
    root_velocity[1:] = np.diff(world[:,0],axis=0)*20.0
    out["root_velocity_m_s"] = np.broadcast_to(root_velocity[None],(2,t,3)).copy()
    return out


def summarize_events(events):
    metrics=("event_f1_1f","event_f1_2f","event_f1_4f","onset_abs_error_frames",
             "onset_signed_error_frames","release_signed_error_frames","iou","duration_error_frames",
             "best_alignment_lag_frames")
    by_seed={}
    for r in events:
        for metric in metrics:
            value=r.get(metric)
            if value is None or not np.isfinite(value): continue
            key=(r["arm"],r["family"],r["readout"],r["event_class"],r["foot"],metric,r["seed"])
            by_seed.setdefault(key,[]).append(float(value))
    seed_mean={k:float(np.mean(v)) for k,v in by_seed.items()}
    grouped={}
    for key,value in seed_mean.items(): grouped.setdefault(key[:-1],{})[key[-1]]=value
    absolute=[]
    for key,vals in sorted(grouped.items(),key=str):
        absolute.append(dict(zip(("arm","family","readout","event_class","foot","metric"),key),
                            n_seed=len(vals),mean=float(np.mean(list(vals.values()))),
                            median=float(np.median(list(vals.values())))))
    paired=[]; rng=np.random.default_rng(7821)
    dims={(k[1],k[2],k[3],k[4],k[5]) for k in grouped}
    for family,readout,event_class,foot,metric in sorted(dims,key=str):
        r=grouped.get(("R",family,readout,event_class,foot,metric),{})
        p=grouped.get(("P",family,readout,event_class,foot,metric),{})
        common=sorted(set(r)&set(p))
        if not common: continue
        x=np.asarray([r[s] for s in common]); y=np.asarray([p[s] for s in common]); d=y-x
        sims=rng.choice(d,(20000,len(d)),replace=True).mean(1) if len(d)>1 else np.array([])
        paired.append(dict(family=family,readout=readout,event_class=event_class,foot=foot,metric=metric,
                           n_seed=len(common),R_mean=float(x.mean()),P_mean=float(y.mean()),P_minus_R=float(d.mean()),
                           CI_low=float(np.quantile(sims,.025)) if len(sims) else np.nan,
                           CI_high=float(np.quantile(sims,.975)) if len(sims) else np.nan))
    return absolute,paired


def summarize_groups(rows, all_plan_ids):
    numeric=("accuracy","balanced_accuracy_supported","macro_f1_supported","mean_prescribed_probability",
             "marginal_nll","brier","mean_3d_support_or_ankle_speed_m_s",
             "mean_horizontal_support_or_ankle_speed_m_s","mean_ankle_speed_m_s","mean_horizontal_ankle_speed_m_s",
             "median_horizontal_support_or_ankle_speed_m_s","airborne_fraction",
             "mean_toe_speed_m_s","mean_horizontal_toe_speed_m_s","mean_abs_vertical_speed_m_s",
             "mean_height_m","max_height_m","mean_heel_height_m","mean_pad_height_m","mean_toe_tip_height_m",
             "mean_pitch_rad","mean_support_acceleration_m_s2",
             "net_support_displacement_m","accumulated_support_path_m","mean_support_vx_m_s","mean_support_vz_m_s",
             "mean_relative_support_vx_m_s","mean_relative_support_vz_m_s",
             "grounded_edge_fraction","above_tolerance_edge_fraction","penetrating_edge_fraction",
             "grounded_fraction","penetration_fraction","root_horizontal_speed_m_s","root_travel_m",
             "mean_penetration_m",
             "max_penetration_m","mean_nonfoot_joint_speed_m_s","root_relative_joint_speed_m_s","mean_root_relative_joint_range_m")
    grouped={}
    for r in rows:
        key=tuple(r.get(k) for k in ("arm","step","family","readout","level","scope","foot"))
        grouped.setdefault(key,[]).append(r)
        overall=(key[0],key[1],"OVERALL",*key[3:])
        grouped.setdefault(overall,[]).append(r)
    summary=[]
    for key, rr in grouped.items():
        out=dict(zip(("arm","step","family","readout","level","scope","foot"),key)); out["rows"]=len(rr)
        for metric in numeric:
            vals=np.asarray([r.get(metric,np.nan) for r in rr],dtype=float)
            if np.isfinite(vals).any(): out[metric]=float(np.nanmean(vals))
        summary.append(out)
    # Pair by seed after averaging all plans within an action family. Seeds,
    # rather than frame edges or repeated plans, are the bootstrap units.
    pairs=[("R","P")]
    lookup={}
    for r in rows:
        if "seed" not in r: continue
        for metric in numeric:
            value=r.get(metric)
            if value is None: continue
            key=(r.get("arm"),r.get("step"),r.get("family"),r.get("readout"),r.get("level"),r.get("scope"),r.get("foot"),metric,r["seed"])
            lookup.setdefault(key,[]).append(value)
    seed_means={k:float(np.nanmean(v)) for k,v in lookup.items() if np.isfinite(v).any()}
    comparisons=[]
    indexed={}
    for k,v in seed_means.items(): indexed.setdefault(k[:8],{})[k[-1]]=v
    dimensions={(k[1],k[2],k[3],k[4],k[5],k[6],k[7]) for k in indexed}
    rng=np.random.default_rng(3407)
    for step,family,readout,level,scope,foot,metric in sorted(dimensions,key=str):
        for aa,bb in pairs:
            a=indexed.get((aa,step,family,readout,level,scope,foot,metric),{})
            b=indexed.get((bb,step,family,readout,level,scope,foot,metric),{})
            common=sorted(set(a)&set(b));
            if not common: continue
            x=np.asarray([a[s] for s in common]); y=np.asarray([b[s] for s in common]); d=y-x
            rec={"comparison":f"{bb}-{aa}","step":step,"family":family,"readout":readout,"level":level,"scope":scope,"foot":foot,"metric":metric,
                 "paired_seeds":len(common),"reference_mean":float(x.mean()),"comparison_mean":float(y.mean()),"difference":float(d.mean()),
                 "percent_change":float(100*d.mean()/x.mean()) if abs(x.mean())>1e-12 else np.nan}
            primary=(metric in {"accuracy","balanced_accuracy_supported","macro_f1_supported","mean_prescribed_probability",
                                "marginal_nll","mean_horizontal_support_or_ankle_speed_m_s","mean_height_m",
                                "grounded_edge_fraction","above_tolerance_edge_fraction","penetrating_edge_fraction",
                                "grounded_fraction","penetration_fraction","root_horizontal_speed_m_s","root_travel_m",
                                "mean_penetration_m",
                                "mean_nonfoot_joint_speed_m_s","root_relative_joint_speed_m_s"})
            if len(d)>1 and primary:
                sims=rng.choice(d,(20000,len(d)),replace=True).mean(1); rec["CI_low"],rec["CI_high"]=map(float,np.quantile(sims,[.025,.975]))
            comparisons.append(rec)
    # Preserve plan-level paired estimates too; repeated plans remain clustered
    # within each seed for the bootstrap.
    plan_lookup={}
    for r in rows:
        if "seed" not in r: continue
        for metric in numeric:
            value=r.get(metric)
            if value is None: continue
            key=(r.get("arm"),r.get("step"),r.get("plan"),r.get("family"),r.get("readout"),r.get("level"),r.get("scope"),r.get("foot"),metric,r["seed"])
            plan_lookup.setdefault(key,[]).append(value)
    plan_means={k:float(np.nanmean(v)) for k,v in plan_lookup.items() if np.isfinite(v).any()}
    plan_indexed={}
    for k,v in plan_means.items(): plan_indexed.setdefault(k[:9],{})[k[-1]]=v
    plan_dims={(k[1],k[2],k[3],k[4],k[5],k[6],k[7],k[8]) for k in plan_indexed}
    for step,plan,family,readout,level,scope,foot,metric in sorted(plan_dims,key=str):
        a=plan_indexed.get(("R",step,plan,family,readout,level,scope,foot,metric),{})
        b=plan_indexed.get(("P",step,plan,family,readout,level,scope,foot,metric),{})
        common=sorted(set(a)&set(b))
        if not common: continue
        x=np.asarray([a[s] for s in common]); y=np.asarray([b[s] for s in common]); d=y-x
        rec={"comparison":"P-R","step":step,"plan":plan,"family":family,"readout":readout,
             "level":level,"scope":scope,"foot":foot,"metric":metric,"paired_seeds":len(common),
             "reference_mean":float(x.mean()),"comparison_mean":float(y.mean()),"difference":float(d.mean()),
             "percent_change":float(100*d.mean()/x.mean()) if abs(x.mean())>1e-12 else np.nan}
        if len(d)>1:
            sims=rng.choice(d,(20000,len(d)),replace=True).mean(1)
            rec["CI_low"],rec["CI_high"]=map(float,np.quantile(sims,[.025,.975]))
        comparisons.append(rec)
    id_groups={}
    for r in all_plan_ids:
        key=(r["arm"],r["step"],r["family"],r["readout"])
        id_groups.setdefault(key,[]).append(r)
    ids=[]
    for key,rr in id_groups.items():
        ids.append({"arm":key[0],"step":key[1],"family":key[2],"readout":key[3],"n_plan_seed":len(rr),
                    "top1":float(np.mean([x["correct_top1"] for x in rr])),"mrr":float(np.mean([x["mrr"] for x in rr])),
                    "mean_margin":float(np.mean([x["margin"] for x in rr])),"tie_fraction":float(np.mean([x["tie"] for x in rr]))})
    return summary,comparisons,ids


def evaluate_motion(arm, step, plan, seed, z):
    world = z["world"].astype(np.float64)
    states = z["states"].astype(np.int64)
    geom = torch.as_tensor(z["geometry"], dtype=torch.float64)
    ankle = torch.as_tensor(np.stack((world[:,7], world[:,8])), dtype=torch.float64)
    toe = torch.as_tensor(np.stack((world[:,10], world[:,11])), dtype=torch.float64)
    points, pitch, _ = foot_measurements(ankle, toe, geom)
    points = points.numpy()
    pitch = pitch.numpy()
    n = len(world); root = world[:,0]
    root_v = np.diff(root, axis=0)[:,[0,2]]*20
    root_speed = np.linalg.norm(root_v, axis=-1)
    p, q = states[:,:-1], states[:,1:]
    stick = (p == q) & np.isin(q, [1,3,5])
    slide = (p == q) & np.isin(q, [2,4,6])
    air = (p == 0) & (q == 0)
    same_region = (p > 0) & (q > 0) & ((p-1)//2 == (q-1)//2)
    mixed = same_region & (p != q)
    # The destination-frame material support landmark is used at both ends of each edge.
    idx = np.where(q >= 5, 2, 1)
    prev_idx = np.arange(2)[:,None]
    t0 = np.arange(n-1)[None,:]
    support0 = points[prev_idx, t0, idx]
    support1 = points[prev_idx, t0+1, idx]
    support_v = (support1-support0)*20
    support_acc = np.diff(support_v,axis=1)*20
    rel_v = (support1 - root[None,1:] - support0 + root[None,:-1])*20
    ankle_v = np.diff(np.stack((world[:,7],world[:,8])), axis=1)*20
    toe_v = np.diff(np.stack((world[:,10],world[:,11])), axis=1)*20
    ankle3 = np.linalg.norm(ankle_v,axis=-1); ankle_h = np.linalg.norm(ankle_v[:,:,[0,2]],axis=-1)
    toe3 = np.linalg.norm(toe_v,axis=-1); toe_h = np.linalg.norm(toe_v[:,:,[0,2]],axis=-1)
    # foot_measurements returns [foot, frame, support_point, xyz].
    support_h = points[:,:,:,1].min(axis=-1)
    hard = {"P1": z["posterior_learned"].argmax(-1), "P2": z["posterior_uniform"].argmax(-1)}
    rows, confusions, events, ids = [], [], [], []
    for foot in (0,1):
        y = states[foot]
        physical_air = event_scores(y == 0, support_h[foot] > 0.020287618041038513)
        events.append({"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"seed":seed,"foot":foot,
                       "readout":"physical_clearance","event_class":"AIR",**physical_air})
        scope_masks = {"full": np.ones(n,dtype=bool), "changed_from_flat": y != 1}
        for readout in ("P1","P2"):
            prob = z["posterior_learned" if readout=="P1" else "posterior_uniform"][foot].astype(np.float64)
            pred = hard[readout][foot]
            granular = [("full7", y, pred, prob),
                        ("behavior3", np.where(y==0,0,np.where(np.isin(y,[1,3,5]),1,2)),
                         np.stack((prob[:,0],prob[:,[1,3,5]].sum(-1),prob[:,[2,4,6]].sum(-1)),axis=-1).argmax(-1),
                         np.stack((prob[:,0],prob[:,[1,3,5]].sum(-1),prob[:,[2,4,6]].sum(-1)),axis=-1)),
                        ("ground2", (y!=0).astype(int), (pred!=0).astype(int),
                         np.stack((prob[:,0],1-prob[:,0]),axis=-1))]
            for level, yy, pp, pr in granular:
                for scope, mask in scope_masks.items():
                    if not mask.any(): continue
                    c = confusion(yy[mask], pp[mask], pr.shape[-1])
                    stats = class_metrics(c)
                    one = np.eye(pr.shape[-1])[yy[mask]]
                    stats.update({"mean_prescribed_probability": float(pr[mask, yy[mask]].mean()),
                                  "marginal_nll": float(-np.log(np.clip(pr[mask, yy[mask]],1e-12,1)).mean()),
                                  "brier": float(((pr[mask]-one)**2).sum(-1).mean())})
                    rows.append({"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"seed":seed,
                                 "foot":"left" if foot==0 else "right","readout":readout,"level":level,"scope":scope,**stats})
                    confusions.append({"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"foot":foot,
                                       "readout":readout,"level":level,"scope":scope,"matrix":json.dumps(c.tolist())})
            baseline = class_metrics(confusion(y, np.ones_like(y), 7))
            baseline_c = confusion(y, np.ones_like(y), 7)
            rows.append({"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"seed":seed,
                         "foot":"left" if foot==0 else "right","readout":readout,
                         "level":"full7_majority_flat_baseline","scope":"full",**baseline})
            confusions.append({"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"foot":foot,
                               "readout":readout,"level":"full7_majority_flat_baseline","scope":"full",
                               "matrix":json.dumps(baseline_c.tolist()),"accuracy":baseline["accuracy"],
                               "balanced_accuracy_supported":baseline["balanced_accuracy_supported"],"macro_f1_supported":baseline["macro_f1_supported"]})
            swapped_prob=prob
            swapped_pred=pred
            swapped_y=states[1-foot]
            swapped_c=confusion(swapped_y,swapped_pred,7)
            swapped_stats=class_metrics(swapped_c)
            swapped_stats.update({"mean_prescribed_probability":float(swapped_prob[np.arange(n),swapped_y].mean()),
                                  "marginal_nll":float(-np.log(np.clip(swapped_prob[np.arange(n),swapped_y],1e-12,1)).mean()),
                                  "brier":float(((swapped_prob-np.eye(7)[swapped_y])**2).sum(-1).mean())})
            rows.append({"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"seed":seed,
                         "foot":"left" if foot==0 else "right","readout":readout,
                         "level":"full7_side_swapped_control","scope":"full",**swapped_stats})
            confusions.append({"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"foot":foot,
                               "readout":readout,"level":"full7_side_swapped_control","scope":"full","matrix":json.dumps(swapped_c.tolist())})
            shifted_y=y[:-1]; shifted_pred=pred[1:]; shifted_prob=prob[1:]
            shifted_c=confusion(shifted_y,shifted_pred,7); shifted_stats=class_metrics(shifted_c)
            shifted_stats.update({"mean_prescribed_probability":float(shifted_prob[np.arange(n-1),shifted_y].mean()),
                                  "marginal_nll":float(-np.log(np.clip(shifted_prob[np.arange(n-1),shifted_y],1e-12,1)).mean()),
                                  "brier":float(((shifted_prob-np.eye(7)[shifted_y])**2).sum(-1).mean())})
            rows.append({"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"seed":seed,
                         "foot":"left" if foot==0 else "right","readout":readout,
                         "level":"full7_shift_plus1_control","scope":"common_frames",**shifted_stats})
            confusions.append({"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"foot":foot,
                               "readout":readout,"level":"full7_shift_plus1_control","scope":"common_frames","matrix":json.dumps(shifted_c.tolist())})
            edge_array = z["posterior_learned_edge" if readout=="P1" else "posterior_uniform_edge"][foot].astype(np.float64)
            state_ids = torch.arange(7)
            edge_labels = classify_contact_transitions(state_ids[:,None],state_ids[None,:]).numpy()
            edge_pr = np.stack([edge_array[...,edge_labels==label].sum(-1) for label in (STICK,SLIDE,2)],axis=-1)
            edge_pred = edge_pr.argmax(-1)
            edge_truth = classify_contact_transitions(torch.as_tensor(p[foot]),torch.as_tensor(q[foot])).numpy()
            edge_scopes={"full":np.ones(n-1,dtype=bool),"intervention":(p[foot]!=1)|(q[foot]!=1)}
            for scope,mask in edge_scopes.items():
                if not mask.any(): continue
                c=confusion(edge_truth[mask],edge_pred[mask],3)
                stats=class_metrics(c)
                edge_one=np.eye(3)[edge_truth[mask]]
                stats.update({"mean_prescribed_probability":float(edge_pr[mask,edge_truth[mask]].mean()),
                              "marginal_nll":float(-np.log(np.clip(edge_pr[mask,edge_truth[mask]],1e-12,1)).mean()),
                              "brier":float(((edge_pr[mask]-edge_one)**2).sum(-1).mean())})
                rows.append({"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"seed":seed,
                             "foot":"left" if foot==0 else "right","readout":readout,"level":"edge_STICK_SLIDE_FREE","scope":scope,**stats})
                confusions.append({"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"foot":foot,
                                   "readout":readout,"level":"edge_STICK_SLIDE_FREE","scope":scope,"matrix":json.dumps(c.tolist())})
            inferred = hard[readout][foot]
            truth_beh = np.where(y==0,0,np.where(np.isin(y,[1,3,5]),1,2))
            pred_beh = np.where(inferred==0,0,np.where(np.isin(inferred,[1,3,5]),1,2))
            for event_class, truth_event, pred_event in (
                    ("GROUND",y!=0,inferred!=0), ("AIR",truth_beh==0,pred_beh==0),
                    ("STICK",truth_beh==1,pred_beh==1), ("SLIDE",truth_beh==2,pred_beh==2)):
                ev = event_scores(truth_event,pred_event)
                events.append({"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"seed":seed,"foot":foot,
                               "readout":readout,"event_class":event_class,**ev})
        # Prescribed-state physical measures; no height filter enters state masks.
        fmetrics = {"STICK":stick[foot], "SLIDE":slide[foot], "AIR":air[foot], "MIXED":mixed[foot]}
        for state_id in range(1,7):
            fmetrics[f"STATE_{state_id}"] = (p[foot] == state_id) & (q[foot] == state_id)
        for category, mask in fmetrics.items():
            if category == "AIR":
                frame_mask = (y == 0)
                speed3 = ankle3[foot]
                horizontal = ankle_h[foot]
                support_speed = np.full(n-1,np.nan)
                disp = np.nan
                height = support_h[foot,frame_mask]
                clearance = height
                regional_points=points[foot,frame_mask]
                matched_mask = frame_mask & np.isin(states[1-foot], [1,3,5])
                matched_target_h = support_h[foot,matched_mask]
                matched_opposite_h = support_h[1-foot,matched_mask]
                matched_target_speed = matched_opposite_speed = np.array([],dtype=np.float64)
            else:
                speed3 = np.linalg.norm(support_v[foot],axis=-1)
                horizontal = np.linalg.norm(support_v[foot][:,[0,2]],axis=-1)
                support_speed = horizontal
                selected_h = points[foot,np.arange(n),np.where(y>=5,2,1),1]
                height = selected_h[1:][mask]
                clearance = height
                regional_points=points[foot,1:][mask]
                matched_mask = slide[foot] & stick[1-foot] if category == "SLIDE" else np.zeros(n-1,dtype=bool)
                matched_target_h = support_h[foot,1:][matched_mask]
                matched_opposite_h = support_h[1-foot,1:][matched_mask]
                matched_target_speed = np.linalg.norm(support_v[foot][matched_mask][:,[0,2]],axis=-1)
                matched_opposite_speed = np.linalg.norm(support_v[1-foot][matched_mask][:,[0,2]],axis=-1)
                intervals = segments(mask)
                net_by_episode = [np.linalg.norm((support_v[foot,a:b][:,[0,2]]/20).sum(0)) for a,b in intervals]
                disp = float(np.mean(net_by_episode)) if net_by_episode else np.nan
            edge_values = mask
            if category == "AIR": edge_values = mask
            state_conditioned = {}
            if category in ("STICK", "SLIDE"):
                # Keep the prescribed persistent-state mask fixed. Split its
                # edges by the existing min-support clearance tolerance; do
                # not use generated height to choose the primary state sample.
                h0, h1 = support_h[foot, :-1], support_h[foot, 1:]
                near_ground = (np.abs(h0) <= 0.020287618041038513) & (np.abs(h1) <= 0.020287618041038513)
                above_tol = (h0 > 0.020287618041038513) | (h1 > 0.020287618041038513)
                below_floor = (h0 < -0.020287618041038513) | (h1 < -0.020287618041038513)
                grounded_mask = mask & near_ground
                airborne_mask = mask & above_tol
                penetrating_mask = mask & below_floor
                state_conditioned = {
                    "grounded_edge_count": int(grounded_mask.sum()),
                    "above_tolerance_edge_count": int(airborne_mask.sum()),
                    "penetrating_edge_count": int(penetrating_mask.sum()),
                    "grounded_edge_fraction": float(grounded_mask.sum()/max(1,mask.sum())),
                    "above_tolerance_edge_fraction": float(airborne_mask.sum()/max(1,mask.sum())),
                    "penetrating_edge_fraction": float(penetrating_mask.sum()/max(1,mask.sum())),
                    "grounded_support_horizontal_speed_m_s": float(np.nanmean(horizontal[grounded_mask])) if grounded_mask.any() else np.nan,
                    "above_tolerance_support_horizontal_speed_m_s": float(np.nanmean(horizontal[airborne_mask])) if airborne_mask.any() else np.nan,
                    "penetrating_support_horizontal_speed_m_s": float(np.nanmean(horizontal[penetrating_mask])) if penetrating_mask.any() else np.nan,
                    "grounded_support_abs_vertical_speed_m_s": float(np.nanmean(np.abs(support_v[foot, grounded_mask, 1]))) if grounded_mask.any() else np.nan,
                    "above_tolerance_support_abs_vertical_speed_m_s": float(np.nanmean(np.abs(support_v[foot, airborne_mask, 1]))) if airborne_mask.any() else np.nan,
                    "penetrating_support_abs_vertical_speed_m_s": float(np.nanmean(np.abs(support_v[foot, penetrating_mask, 1]))) if penetrating_mask.any() else np.nan,
                }
            rows.append({"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"seed":seed,
                         "foot":"left" if foot==0 else "right","readout":"physical","level":category,"scope":"prescribed",
                         "frames":int(len(height)),"edges":int(edge_values.sum()),"mean_3d_support_or_ankle_speed_m_s":float(np.nanmean(speed3[edge_values])) if edge_values.any() else np.nan,
                         "mean_horizontal_support_or_ankle_speed_m_s":float(np.nanmean(horizontal[edge_values])) if edge_values.any() else np.nan,
                         "median_horizontal_support_or_ankle_speed_m_s":float(np.nanmedian(horizontal[edge_values])) if edge_values.any() else np.nan,
                         "mean_ankle_speed_m_s":float(np.nanmean(ankle3[foot,edge_values])) if edge_values.any() else np.nan,
                         "mean_horizontal_ankle_speed_m_s":float(np.nanmean(ankle_h[foot,edge_values])) if edge_values.any() else np.nan,
                         "mean_toe_speed_m_s":float(np.nanmean(toe3[foot,edge_values])) if edge_values.any() else np.nan,
                         "mean_horizontal_toe_speed_m_s":float(np.nanmean(toe_h[foot,edge_values])) if edge_values.any() else np.nan,
                         "mean_abs_vertical_ankle_speed_m_s":float(np.nanmean(np.abs(ankle_v[foot,edge_values,1]))) if edge_values.any() else np.nan,
                         "mean_abs_vertical_toe_speed_m_s":float(np.nanmean(np.abs(toe_v[foot,edge_values,1]))) if edge_values.any() else np.nan,
                         "mean_abs_vertical_speed_m_s":float(np.nanmean(np.abs((ankle_v if category=="AIR" else support_v)[foot][edge_values,1]))) if edge_values.any() else np.nan,
                         "mean_height_m":float(np.nanmean(height)) if len(height) else np.nan,
                         "median_height_m":float(np.nanmedian(height)) if len(height) else np.nan,
                         "max_height_m":float(np.nanmax(height)) if len(height) else np.nan,
                         "mean_heel_height_m":float(np.nanmean(regional_points[:,0,1])) if len(regional_points) else np.nan,
                         "mean_pad_height_m":float(np.nanmean(regional_points[:,1,1])) if len(regional_points) else np.nan,
                         "mean_toe_tip_height_m":float(np.nanmean(regional_points[:,2,1])) if len(regional_points) else np.nan,
                         "mean_pitch_rad":float(np.nanmean(pitch[foot,1:][mask])) if category != "AIR" and mask.any() else np.nan,
                         "mean_support_acceleration_m_s2":float(np.nanmean(np.linalg.norm(support_acc[foot][mask[:-1]&mask[1:]],axis=-1))) if category != "AIR" and len(mask)>1 and (mask[:-1]&mask[1:]).any() else np.nan,
                         "net_support_displacement_m":disp,
                         "accumulated_support_path_m":float(np.nansum(horizontal[edge_values]/20)) if edge_values.any() else np.nan,
                         "mean_support_vx_m_s":float(np.nanmean(support_v[foot,edge_values,0])) if category != "AIR" and edge_values.any() else np.nan,
                         "mean_support_vz_m_s":float(np.nanmean(support_v[foot,edge_values,2])) if category != "AIR" and edge_values.any() else np.nan,
                         "mean_root_vx_m_s":float(np.nanmean(root_v[edge_values,0])) if edge_values.any() else np.nan,
                         "mean_root_vz_m_s":float(np.nanmean(root_v[edge_values,1])) if edge_values.any() else np.nan,
                         "mean_relative_support_vx_m_s":float(np.nanmean(rel_v[foot,edge_values,0])) if category != "AIR" and edge_values.any() else np.nan,
                         "mean_relative_support_vz_m_s":float(np.nanmean(rel_v[foot,edge_values,2])) if category != "AIR" and edge_values.any() else np.nan,
                         "grounded_fraction":float(np.mean(np.abs(height)<=0.020287618041038513)) if len(height) else np.nan,
                         "airborne_fraction":float(np.mean(height>0.020287618041038513)) if category=="AIR" and len(height) else np.nan,
                         "penetration_fraction":float(np.mean(height<0)) if len(height) else np.nan,
                         "mean_penetration_m":float(np.mean(np.maximum(-height,0))) if len(height) else np.nan,
                         "max_penetration_m":float(max(0,-np.nanmin(height))) if len(height) else np.nan,
                         "matched_opposite_count":int(len(matched_target_h)),
                         "matched_target_height_m":float(np.mean(matched_target_h)) if len(matched_target_h) else np.nan,
                         "matched_target_height_median_m":float(np.median(matched_target_h)) if len(matched_target_h) else np.nan,
                         "matched_opposite_height_m":float(np.mean(matched_opposite_h)) if len(matched_opposite_h) else np.nan,
                         "matched_opposite_height_median_m":float(np.median(matched_opposite_h)) if len(matched_opposite_h) else np.nan,
                         "matched_height_delta_m":float(np.mean(matched_target_h-matched_opposite_h)) if len(matched_target_h) else np.nan,
                         "matched_height_delta_median_m":float(np.median(matched_target_h-matched_opposite_h)) if len(matched_target_h) else np.nan,
                         "matched_target_above_tolerance_fraction":float(np.mean(matched_target_h>0.020287618041038513)) if len(matched_target_h) else np.nan,
                         "matched_opposite_grounded_fraction":float(np.mean(np.abs(matched_opposite_h)<=0.020287618041038513)) if len(matched_opposite_h) else np.nan,
                         "matched_both_execution_fraction":float(np.mean((matched_target_h>0.020287618041038513)&(np.abs(matched_opposite_h)<=0.020287618041038513))) if len(matched_target_h) else np.nan,
                         "matched_target_speed_m_s":float(np.mean(matched_target_speed)) if len(matched_target_speed) else np.nan,
                         "matched_opposite_speed_m_s":float(np.mean(matched_opposite_speed)) if len(matched_opposite_speed) else np.nan,
                         "matched_speed_delta_m_s":float(np.mean(matched_target_speed-matched_opposite_speed)) if len(matched_target_speed) else np.nan,
                         "lift_window_left_height_m":float(np.mean(support_h[0,np.any(states==0,axis=0)])) if category=="AIR" and np.any(states==0) else np.nan,
                         "lift_window_right_height_m":float(np.mean(support_h[1,np.any(states==0,axis=0)])) if category=="AIR" and np.any(states==0) else np.nan,
                         **state_conditioned})
        evpred = hard["P1"][foot]
        events[-1].update({"posterior":"P1","motion_state_accuracy":float((evpred==y).mean())})
    root_row = {"arm":arm,"step":step,"plan":plan,"family":FAMILY.get(plan,"OTHER"),"seed":seed,"foot":"both","readout":"physical","level":"ROOT","scope":"full","frames":n,"edges":n-1,
                "root_horizontal_speed_m_s":float(root_speed.mean()),"root_travel_m":float(root_speed.sum()/20),
                "mean_nonfoot_joint_speed_m_s":float(np.linalg.norm(np.diff(world[:,[1,2,3,4,5,6,9,12,13,14,15,16,17,18,19,20,21]],axis=0)*20,axis=-1).mean()),
                "root_relative_joint_speed_m_s":float(np.linalg.norm(np.diff(world[:,1:]-root[:,None],axis=0)*20,axis=-1).mean()),
                "mean_root_relative_joint_range_m":float(np.linalg.norm(np.ptp(world[:,1:]-root[:,None],axis=0),axis=-1).mean()),
                "mean_support_height_m":float(support_h.mean()),"penetration_fraction":float((support_h<0).mean()),
                "max_penetration_m":float(max(0,-support_h.min()))}
    rows.append(root_row)
    # Marginal path scores are explicitly approximate; they are not joint path likelihoods.
    for family, members in GROUPS.items():
        if plan not in members: continue
        for readout, key in (("P1","posterior_learned"),("P2","posterior_uniform")):
            scores=[]
            for candidate in members:
                cand = np.asarray(PLANS[candidate]["states"],dtype=np.int64)
                prob = z[key].astype(np.float64)
                scores.append(float(np.log(np.clip(np.take_along_axis(prob,cand[...,None],axis=-1)[...,0],1e-12,1)).mean()))
            order = np.argsort(-np.asarray(scores),kind="stable")
            actual_rank = int(np.where(order==members.index(plan))[0][0])+1
            top_score=scores[order[0]]
            tie=sum(abs(v-top_score)<1e-9 for v in scores)>1
            ids.append({"arm":arm,"step":step,"family":family,"plan":plan,"seed":seed,"readout":readout,
                        "score":scores[members.index(plan)],"top_candidate":members[int(order[0])],"rank":actual_rank,
                        "correct_top1":int(actual_rank==1 and not tie),"mrr":1/actual_rank,"margin":scores[members.index(plan)]-max(v for i,v in enumerate(scores) if i!=members.index(plan)),
                        "tie":int(tie),"candidate_scores":json.dumps(dict(zip(members,scores)))})
    return rows, confusions, events, ids


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--weights",choices=("raw","ema"),action="append")
    requested=parser.parse_args().weights or ["raw","ema"]
    for weights in requested:
        rows=[]; confusions=[]; events=[]; ids=[]; frame_data=[]
        for arm in ("R", "P"):
            for plan in PLANS:
                for seed in SEEDS:
                    z=load_motion(arm,2000,plan,seed,weights)
                    result=evaluate_motion(arm,2000,plan,seed,z)
                    rows.extend(result[0]); confusions.extend(result[1]); events.extend(result[2]); ids.extend(result[3])
                    frame_data.append(frame_measurements(arm,weights,plan,seed,z))
        out=OUT/weights
        out.mkdir(parents=True,exist_ok=True)
        action_summary,paired,plan_summary=summarize_groups(rows,ids)
        event_summary,event_paired=summarize_events(events)
        for name,data in (("per_motion.csv",rows),("confusion_matrices.csv",confusions),("events.csv",events),
                          ("plan_identification.csv",ids),("action_summary.csv",action_summary),
                          ("paired_arm_differences.csv",paired),("plan_identification_summary.csv",plan_summary)):
            keys=list(dict.fromkeys(k for row in data for k in row))
            with (out/name).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(data)
        for name,data in (("event_summary.csv",event_summary),("event_paired_differences.csv",event_paired)):
            keys=list(dict.fromkeys(k for row in data for k in row))
            with (out/name).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(data)
        np.savez_compressed(out/"per_frame_physical_measurements.npz",
                            **{key:np.concatenate([item[key].reshape((-1,)+item[key].shape[2:]) if item[key].ndim>2 else item[key].reshape(-1)
                                                   for item in frame_data]) for key in frame_data[0]})
        print(f"summarized {len(PLANS)*8*2} {weights} motions; see {out}")


if __name__ == "__main__":
    main()
