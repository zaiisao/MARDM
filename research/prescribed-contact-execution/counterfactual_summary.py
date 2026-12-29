"""Matched plan-pair summaries from summarize_prescribed_contact.py outputs."""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
IN=HERE.parent/"prescribed-contact-physics-comparison"/"results"
SIDE_PAIRS=[
    ("lift_early","02_lift_left_early","03_lift_right_early","AIR"),
    ("lift_late","04_lift_left_late","05_lift_right_late","AIR"),
    ("alternate","06_alternate_left_first","07_alternate_right_first","AIR"),
    ("slide","08_slide_left","09_slide_right","SLIDE"),
    ("toe","12_left_toe_support","13_right_toe_support","STATE_5"),
    ("walk","15_walk_left_first","16_walk_right_first","AIR"),
]
TIMING_PAIRS=[
    ("lift_left_timing","02_lift_left_early","04_lift_left_late","left","AIR",28),
    ("lift_right_timing","03_lift_right_early","05_lift_right_late","right","AIR",28),
    ("slide_left_timing","08_slide_left","10_slide_left_delayed","left","SLIDE",16),
]


def main():
    global IN
    weights = sys.argv[1] if len(sys.argv) > 1 else "raw"
    if weights not in ("raw", "ema"):
        raise ValueError("weight type must be raw or ema")
    IN = IN / weights
    d=pd.read_csv(IN/"per_motion.csv",low_memory=False)
    physical=d[(d.readout=="physical")].set_index(["arm","step","plan","seed","foot","level"])
    event=pd.read_csv(IN/"events.csv",low_memory=False).set_index(["arm","step","plan","seed","foot","readout","event_class"])
    def get(arm,step,plan,seed,foot,level,col):
        try: return float(physical.loc[(arm,step,plan,seed,foot,level),col])
        except (KeyError,TypeError): return np.nan
    rows=[]
    for arm in ("R", "P"):
      for step in (2000,):
       for case,left_plan,right_plan,target_level in SIDE_PAIRS:
        for seed in range(2026122901,2026122909):
            for plan,foot,other,side in ((left_plan,"left","right","left"),(right_plan,"right","left","right")):
                speed=get(arm,step,plan,seed,foot,target_level,"mean_horizontal_support_or_ankle_speed_m_s")
                height=get(arm,step,plan,seed,foot,target_level,"mean_height_m")
                grounded=get(arm,step,plan,seed,foot,target_level,"grounded_fraction")
                opposite=get(arm,step,plan,seed,other,"STICK","mean_horizontal_support_or_ankle_speed_m_s")
                opposite_h=get(arm,step,plan,seed,other,"STICK","mean_height_m")
                matched_h=get(arm,step,plan,seed,foot,target_level,"matched_target_height_m")
                matched_opp_h=get(arm,step,plan,seed,foot,target_level,"matched_opposite_height_m")
                matched_delta_h=get(arm,step,plan,seed,foot,target_level,"matched_height_delta_m")
                matched_target_ground=get(arm,step,plan,seed,foot,target_level,"matched_target_above_tolerance_fraction")
                matched_opp_ground=get(arm,step,plan,seed,foot,target_level,"matched_opposite_grounded_fraction")
                matched_both=get(arm,step,plan,seed,foot,target_level,"matched_both_execution_fraction")
                matched_speed=get(arm,step,plan,seed,foot,target_level,"matched_target_speed_m_s")
                matched_opposite_speed=get(arm,step,plan,seed,foot,target_level,"matched_opposite_speed_m_s")
                if case.startswith("lift") or case == "slide":
                    height, opposite_h, height_delta = matched_h, matched_opp_h, matched_delta_h
                else:
                    height_delta = height-opposite_h
                if case == "slide" and np.isfinite(matched_speed):
                    speed,opposite=matched_speed,matched_opposite_speed
                relx=get(arm,step,plan,seed,foot,target_level,"mean_relative_support_vx_m_s")
                relz=get(arm,step,plan,seed,foot,target_level,"mean_relative_support_vz_m_s")
                oprelx=get(arm,step,plan,seed,other,"STICK","mean_relative_support_vx_m_s")
                oprelz=get(arm,step,plan,seed,other,"STICK","mean_relative_support_vz_m_s")
                rootx=get(arm,step,plan,seed,foot,target_level,"mean_root_vx_m_s")
                rootz=get(arm,step,plan,seed,foot,target_level,"mean_root_vz_m_s")
                svx=get(arm,step,plan,seed,foot,target_level,"mean_support_vx_m_s")
                svz=get(arm,step,plan,seed,foot,target_level,"mean_support_vz_m_s")
                heel=get(arm,step,plan,seed,foot,target_level,"mean_heel_height_m")
                tip=get(arm,step,plan,seed,foot,target_level,"mean_toe_tip_height_m")
                root_speed=get(arm,step,plan,seed,"both","ROOT","root_horizontal_speed_m_s")
                travel=get(arm,step,plan,seed,"both","ROOT","root_travel_m")
                nonfoot=get(arm,step,plan,seed,"both","ROOT","mean_nonfoot_joint_speed_m_s")
                rows.append(dict(kind="side",arm=arm,step=step,case=case,seed=seed,plan=plan,side=side,
                                 target_speed_m_s=speed,target_height_m=height,target_grounded_fraction=grounded,
                                 opposite_stick_speed_m_s=opposite,opposite_stick_height_m=opposite_h,
                                 target_minus_opposite_speed_m_s=speed-opposite,
                                 target_minus_opposite_height_m=height_delta,
                                 target_above_tolerance_fraction=matched_target_ground,
                                 opposite_grounded_fraction=matched_opp_ground,
                                 both_execution_fraction=matched_both,
                                 target_support_vx_m_s=svx,target_support_vz_m_s=svz,
                                 target_root_vx_m_s=rootx,target_root_vz_m_s=rootz,
                                 target_relative_vx_m_s=relx,target_relative_vz_m_s=relz,
                                 opposite_relative_vx_m_s=oprelx,opposite_relative_vz_m_s=oprelz,
                                 heel_minus_tip_height_m=heel-tip if np.isfinite(heel+tip) else np.nan,
                                 root_speed_m_s=root_speed,root_travel_m=travel,nonfoot_speed_m_s=nonfoot))
       for case,early,late,foot,event_class,shift in TIMING_PAIRS:
        for seed in range(2026122901,2026122909):
            foot_idx=0 if foot=="left" else 1
            for event_readout in ("P1", "physical_clearance"):
                vals=[]
                for plan in (early,late):
                    try: e=event.loc[(arm,step,plan,seed,foot_idx,event_readout,event_class)]
                    except KeyError: e={"matched_events_4f":0,"onset_signed_error_frames":np.nan}
                    vals.append(e)
                early_match=float(vals[0]["matched_events_4f"])>0; late_match=float(vals[1]["matched_events_4f"])>0
                realized=(shift+float(vals[1]["onset_signed_error_frames"])-float(vals[0]["onset_signed_error_frames"])) if early_match and late_match else np.nan
                rows.append(dict(kind="timing",arm=arm,step=step,case=case,event_readout=event_readout,seed=seed,early_plan=early,late_plan=late,
                                 requested_shift_frames=shift,early_matched=early_match,late_matched=late_match,
                                 realized_shift_frames=realized,timing_gain=realized/shift if np.isfinite(realized) else np.nan,
                                 correct_shift_direction=bool(realized>0) if np.isfinite(realized) else False))
    per=pd.DataFrame(rows); per.to_csv(IN/"counterfactual_pairs.csv",index=False)
    rng=np.random.default_rng(3407); summary=[]
    for key,g in per.groupby(["kind","arm","step","case"] + (["event_readout"] if "event_readout" in per.columns else []),dropna=False):
        unit=g.groupby("seed",as_index=False).mean(numeric_only=True) if key[0]=="side" else g
        rec=dict(zip(("kind","arm","step","case","event_readout"),key),n_seed=unit.seed.nunique())
        for col in unit.select_dtypes(include=[np.number]).columns:
            if col in {"seed","step","requested_shift_frames"}: continue
            x=unit[col].dropna().to_numpy()
            if not len(x): continue
            rec[col+"_mean"]=float(x.mean()); rec[col+"_median"]=float(np.median(x))
            if len(x)>1:
                sims=rng.choice(x,(20000,len(x)),replace=True).mean(1)
                rec[col+"_CI_low"],rec[col+"_CI_high"]=map(float,np.quantile(sims,[.025,.975]))
        if key[0]=="side":
            left=g[g.side=="left"].set_index("seed"); right=g[g.side=="right"].set_index("seed")
            common=sorted(set(left.index)&set(right.index))
            lm=left.loc[common,"target_minus_opposite_height_m"].to_numpy(); rm=right.loc[common,"target_minus_opposite_height_m"].to_numpy()
            ls=left.loc[common,"target_minus_opposite_speed_m_s"].to_numpy(); rs=right.loc[common,"target_minus_opposite_speed_m_s"].to_numpy()
            rec["left_clearance_success_fraction"]=float(np.mean(lm>0)) if key[3].startswith("lift") else np.nan
            rec["right_clearance_success_fraction"]=float(np.mean(rm>0)) if key[3].startswith("lift") else np.nan
            rec["both_sides_clearance_success_fraction"]=float(np.mean((lm>0)&(rm>0))) if key[3].startswith("lift") else np.nan
            if key[3].startswith("lift"):
                rec["target_advantage_gt_2cm_fraction"]=float(np.mean(np.r_[lm,rm]>.02))
                rec["target_advantage_gt_5cm_fraction"]=float(np.mean(np.r_[lm,rm]>.05))
                rec["both_execution_fraction_mean"]=float(unit.both_execution_fraction.mean())
            rec["left_target_speed_exceeds_opposite_fraction"]=float(np.mean(ls>0))
            rec["right_target_speed_exceeds_opposite_fraction"]=float(np.mean(rs>0))
            rec["grounded_fraction_mean"]=float(unit.target_grounded_fraction.mean())
        else:
            rec["both_events_matched_fraction"]=float((g.early_matched&g.late_matched).mean())
            rec["correct_direction_fraction_unconditional"]=float(g.correct_shift_direction.mean())
        summary.append(rec)
    pd.DataFrame(summary).to_csv(IN/"counterfactual_summary.csv",index=False)
    # Lift reports preserve the independent seed as the paired resampling unit.
    lift=per[(per.kind=="side") & per.case.str.startswith("lift")].copy()
    lift_rows=[]
    for key,g in lift.groupby(["arm","step","case","side"]):
        r=dict(arm=key[0],step=key[1],case=key[2],side=key[3],n_comparisons=g.seed.nunique())
        for col in ("target_height_m","opposite_stick_height_m","target_minus_opposite_height_m",
                    "target_above_tolerance_fraction","opposite_grounded_fraction","both_execution_fraction"):
            x=g.groupby("seed")[col].mean().dropna().to_numpy()
            if len(x):
                r[col+"_mean"]=float(x.mean());r[col+"_median"]=float(np.median(x))
                if len(x)>1:
                    sims=rng.choice(x,(20000,len(x)),replace=True).mean(1)
                    r[col+"_CI_low"],r[col+"_CI_high"]=map(float,np.quantile(sims,[.025,.975]))
        delta=g.groupby("seed").target_minus_opposite_height_m.mean().dropna().to_numpy()
        r["advantage_gt_0_fraction"]=float(np.mean(delta>0)) if len(delta) else np.nan
        r["advantage_gt_2cm_fraction"]=float(np.mean(delta>.02)) if len(delta) else np.nan
        r["advantage_gt_5cm_fraction"]=float(np.mean(delta>.05)) if len(delta) else np.nan
        both_frames=g.groupby("seed").both_execution_fraction.mean().dropna().to_numpy()
        r["all_air_frames_both_conditions_met_fraction"]=float(np.mean(both_frames>=1-1e-12)) if len(both_frames) else np.nan
        lift_rows.append(r)
    # A paired seed succeeds bilaterally only if every prescribed AIR frame in
    # both the left-lift and right-lift generations meets the geometric rule.
    pair_rows=[]
    for (arm,step,case),g in lift.groupby(["arm","step","case"]):
        by=g.groupby(["seed","side"]).both_execution_fraction.mean().unstack("side")
        if "left" not in by or "right" not in by: continue
        ok=(by.left>=1-1e-12)&(by.right>=1-1e-12)
        pair_rows.append(dict(arm=arm,step=step,case=case,n_seed=len(ok),
                              both_left_and_right_all_frames_success_fraction=float(ok.mean())))
    pd.DataFrame(pair_rows).to_csv(IN/"lift_bilateral_success.csv",index=False)
    arch_rows=[]
    for step in (2000,):
      for case in ("lift_early","lift_late"):
       for side in ("left","right"):
        for a,b in (("R","P"),):
            aa=lift[(lift.arm==a)&(lift.step==step)&(lift.case==case)&(lift.side==side)].set_index("seed")
            bb=lift[(lift.arm==b)&(lift.step==step)&(lift.case==case)&(lift.side==side)].set_index("seed")
            common=sorted(set(aa.index)&set(bb.index))
            for metric in ("target_minus_opposite_height_m","target_above_tolerance_fraction","both_execution_fraction"):
                x=aa.loc[common,metric].to_numpy(float);y=bb.loc[common,metric].to_numpy(float)
                d=y-x
                sims=rng.choice(d,(20000,len(d)),replace=True).mean(1) if len(d) else np.array([])
                arch_rows.append(dict(step=step,case=case,side=side,contrast=f"{b}-{a}",metric=metric,n_seed=len(d),
                                      reference_mean=float(x.mean()) if len(d) else np.nan,
                                      comparison_mean=float(y.mean()) if len(d) else np.nan,
                                      paired_difference=float(d.mean()) if len(d) else np.nan,
                                      CI_low=float(np.quantile(sims,.025)) if len(d) else np.nan,
                                      CI_high=float(np.quantile(sims,.975)) if len(d) else np.nan))
    pd.DataFrame(arch_rows).to_csv(IN/"lift_architecture_differences.csv",index=False)
    pd.DataFrame(lift_rows).to_csv(IN/"lift_execution.csv",index=False)

    # Causal same-window side response: a plan's AIR window is reused for both feet.
    causal_rows=[]
    for arm in ("R", "P"):
      for step in (2000,):
       for case,left_plan,right_plan in (("early","02_lift_left_early","03_lift_right_early"),
                                         ("late","04_lift_left_late","05_lift_right_late")):
        for seed in range(2026122901,2026122909):
            def window_height(plan,foot):
                try: return float(physical.loc[(arm,step,plan,seed,foot,"AIR"),f"lift_window_{foot}_height_m"])
                except (KeyError,TypeError): return np.nan
            ll,lr=window_height(left_plan,"left"),window_height(right_plan,"left")
            rr,rl=window_height(right_plan,"right"),window_height(left_plan,"right")
            causal_rows.append(dict(arm=arm,step=step,timing=case,seed=seed,
                                    left_foot_effect_m=ll-lr,right_foot_effect_m=rr-rl,
                                    left_height_under_left_plan_m=ll,left_height_under_right_plan_m=lr,
                                    right_height_under_right_plan_m=rr,right_height_under_left_plan_m=rl))
    causal=pd.DataFrame(causal_rows); causal.to_csv(IN/"lift_causal_pairs.csv",index=False)
    causal_summary=[]
    for key,g in causal.groupby(["arm","step","timing"]):
        row=dict(arm=key[0],step=key[1],timing=key[2],n_seed=g.seed.nunique())
        for col in ("left_foot_effect_m","right_foot_effect_m"):
            x=g.groupby("seed")[col].mean().dropna().to_numpy()
            if len(x):
                row[col+"_mean"]=float(x.mean());row[col+"_median"]=float(np.median(x))
                row[col+"_positive_fraction"]=float(np.mean(x>0))
                if len(x)>1:
                    sims=rng.choice(x,(20000,len(x)),replace=True).mean(1)
                    row[col+"_CI_low"],row[col+"_CI_high"]=map(float,np.quantile(sims,[.025,.975]))
        both=(g.left_foot_effect_m>0)&(g.right_foot_effect_m>0)
        row["both_sides_positive_fraction"]=float(both.mean())
        causal_summary.append(row)
    pd.DataFrame(causal_summary).to_csv(IN/"lift_causal_summary.csv",index=False)
    frame_path=IN/"per_frame_physical_measurements.npz"
    with np.load(frame_path,allow_pickle=False) as z:
        frame={k:z[k] for k in z.files}
    def motion(arm,seed,plan,foot):
        m=(frame['arm']==arm)&(frame['weights']==weights)&(frame['plan']==plan)&(frame['seed']==seed)&(frame['foot']==foot)
        ix=np.flatnonzero(m); ix=ix[np.argsort(frame['frame'][ix])]
        if not len(ix): raise KeyError((arm,seed,plan,foot))
        return {k:v[ix] for k,v in frame.items()}
    local_pairs=[('lift_early','02_lift_left_early','03_lift_right_early','AIR'),
                 ('lift_late','04_lift_left_late','05_lift_right_late','AIR'),
                 ('alternate','06_alternate_left_first','07_alternate_right_first','AIR'),
                 ('slide','08_slide_left','09_slide_right','SLIDE'),
                 ('walk','15_walk_left_first','16_walk_right_first','AIR')]
    local_rows=[]
    state_set={'AIR':{0},'SLIDE':{2,4,6}}
    for arm in ('R','P'):
      for case,left_plan,right_plan,category in local_pairs:
       for seed in range(2026122901,2026122909):
        lp=[motion(arm,seed,left_plan,f) for f in (0,1)]
        rp=[motion(arm,seed,right_plan,f) for f in (0,1)]
        state_l=np.stack([x['prescribed_state'] for x in lp]); state_r=np.stack([x['prescribed_state'] for x in rp])
        if state_l.shape!=state_r.shape: raise ValueError(f'matched plan lengths differ: {case}/{seed}')
        mask_l=np.isin(state_l,list(state_set[category])).any(axis=0)
        mask_r=np.isin(state_r,list(state_set[category])).any(axis=0)
        window=mask_l|mask_r
        for location,mask in (('inside',window),('outside',~window)):
            if not mask.any(): continue
            metric='support_clearance_m' if category=='AIR' else 'support_horizontal_speed_m_s'
            def mean(x,foot,key):
                v=x[foot][key][mask]
                return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
            left_effect=mean(lp,0,metric)-mean(rp,0,metric)
            right_effect=mean(rp,1,metric)-mean(lp,1,metric)
            target=(left_effect+right_effect)/2
            opposite=((mean(lp,1,metric)-mean(rp,1,metric))+
                      (mean(rp,0,metric)-mean(lp,0,metric)))/2
            root_delta=(mean(lp,0,'root_horizontal_speed_m_s')+
                        mean(lp,1,'root_horizontal_speed_m_s')-
                        mean(rp,0,'root_horizontal_speed_m_s')-
                        mean(rp,1,'root_horizontal_speed_m_s'))/2
            local_rows.append(dict(arm=arm,weights=weights,case=case,seed=seed,location=location,
                                   metric=metric,n_frames=int(mask.sum()),windows_equal=bool(np.array_equal(mask_l,mask_r)),
                                   intended_foot_response=target,opposite_foot_response=opposite,
                                   intended_minus_opposite=target-opposite,
                                   absolute_intended_response=abs(target),root_horizontal_speed_delta=root_delta))
    local=pd.DataFrame(local_rows)
    local.to_csv(IN/"response_localization.csv",index=False)
    fields=('intended_foot_response','opposite_foot_response','intended_minus_opposite',
            'absolute_intended_response','root_horizontal_speed_delta')
    local_summary=[]
    for (arm,case,location,metric),g in local.groupby(['arm','case','location','metric']):
        local_summary.append(dict(arm=arm,weights=weights,case=case,location=location,metric=metric,
                                  n_seed=g.seed.nunique(),n_frames=int(g.n_frames.sum()),
                                  **{f+'_mean':float(g.groupby('seed')[f].mean().mean()) for f in fields}))
    ls=pd.DataFrame(local_summary)
    ls.to_csv(IN/"response_localization_summary.csv",index=False)
    paired=[]; rng=np.random.default_rng(3407)
    for (case,location,metric),g in local.groupby(['case','location','metric']):
        a=g[g.arm=='R'].set_index('seed'); b=g[g.arm=='P'].set_index('seed'); common=sorted(set(a.index)&set(b.index))
        for field in fields:
            d=b.loc[common,field].to_numpy(float)-a.loc[common,field].to_numpy(float)
            sims=rng.choice(d,(20000,len(d)),replace=True).mean(1) if len(d)>1 else np.array([])
            paired.append(dict(weights=weights,case=case,location=location,metric=metric,field=field,n_seed=len(d),
                               R_mean=float(a.loc[common,field].mean()) if len(d) else np.nan,
                               P_mean=float(b.loc[common,field].mean()) if len(d) else np.nan,
                               P_minus_R=float(d.mean()) if len(d) else np.nan,
                               CI_low=float(np.quantile(sims,.025)) if len(sims) else np.nan,
                               CI_high=float(np.quantile(sims,.975)) if len(sims) else np.nan))
    pd.DataFrame(paired).to_csv(IN/"response_localization_paired.csv",index=False)
    print(f"wrote {len(per)} matched seed rows and {len(summary)} summaries to {IN}")


if __name__=="__main__": main()
