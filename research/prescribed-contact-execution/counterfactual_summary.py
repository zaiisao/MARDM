"""Matched plan-pair summaries from summarize_prescribed_contact.py outputs."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
IN=HERE/"results"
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
    d=pd.read_csv(IN/"per_motion.csv",low_memory=False)
    physical=d[(d.readout=="physical")].set_index(["arm","step","plan","seed","foot","level"])
    event=pd.read_csv(IN/"events.csv",low_memory=False).set_index(["arm","step","plan","seed","foot","readout","event_class"])
    def get(arm,step,plan,seed,foot,level,col):
        try: return float(physical.loc[(arm,step,plan,seed,foot,level),col])
        except (KeyError,TypeError): return np.nan
    rows=[]
    for arm in "ABCD":
      for step in (1000,2000):
       for case,left_plan,right_plan,target_level in SIDE_PAIRS:
        for seed in range(2026122901,2026122909):
            for plan,foot,other,side in ((left_plan,"left","right","left"),(right_plan,"right","left","right")):
                speed=get(arm,step,plan,seed,foot,target_level,"mean_horizontal_support_or_ankle_speed_m_s")
                height=get(arm,step,plan,seed,foot,target_level,"mean_height_m")
                grounded=get(arm,step,plan,seed,foot,target_level,"grounded_fraction")
                opposite=get(arm,step,plan,seed,other,"STICK","mean_horizontal_support_or_ankle_speed_m_s")
                opposite_h=get(arm,step,plan,seed,other,"STICK","mean_height_m")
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
                                 target_minus_opposite_height_m=height-opposite_h,
                                 target_support_vx_m_s=svx,target_support_vz_m_s=svz,
                                 target_root_vx_m_s=rootx,target_root_vz_m_s=rootz,
                                 target_relative_vx_m_s=relx,target_relative_vz_m_s=relz,
                                 opposite_relative_vx_m_s=oprelx,opposite_relative_vz_m_s=oprelz,
                                 heel_minus_tip_height_m=heel-tip if np.isfinite(heel+tip) else np.nan,
                                 root_speed_m_s=root_speed,root_travel_m=travel,nonfoot_speed_m_s=nonfoot))
       for case,early,late,foot,event_class,shift in TIMING_PAIRS:
        for seed in range(2026122901,2026122909):
            vals=[]
            foot_idx=0 if foot=="left" else 1
            for plan in (early,late):
                try: e=event.loc[(arm,step,plan,seed,foot_idx,"P1",event_class)]
                except KeyError: e={"matched_events_4f":0,"onset_signed_error_frames":np.nan}
                vals.append(e)
            early_match=float(vals[0]["matched_events_4f"])>0; late_match=float(vals[1]["matched_events_4f"])>0
            realized=(shift+float(vals[1]["onset_signed_error_frames"])-float(vals[0]["onset_signed_error_frames"])) if early_match and late_match else np.nan
            rows.append(dict(kind="timing",arm=arm,step=step,case=case,seed=seed,early_plan=early,late_plan=late,
                             requested_shift_frames=shift,early_matched=early_match,late_matched=late_match,
                             realized_shift_frames=realized,timing_gain=realized/shift if np.isfinite(realized) else np.nan,
                             correct_shift_direction=bool(realized>0) if np.isfinite(realized) else False))
    per=pd.DataFrame(rows); per.to_csv(IN/"counterfactual_pairs.csv",index=False)
    rng=np.random.default_rng(3407); summary=[]
    for key,g in per.groupby(["kind","arm","step","case"],dropna=False):
        unit=g.groupby("seed",as_index=False).mean(numeric_only=True) if key[0]=="side" else g
        rec=dict(zip(("kind","arm","step","case"),key),n_seed=unit.seed.nunique())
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
            rec["left_target_speed_exceeds_opposite_fraction"]=float(np.mean(ls>0))
            rec["right_target_speed_exceeds_opposite_fraction"]=float(np.mean(rs>0))
            rec["grounded_fraction_mean"]=float(unit.target_grounded_fraction.mean())
        else:
            rec["both_events_matched_fraction"]=float((g.early_matched&g.late_matched).mean())
            rec["correct_direction_fraction_unconditional"]=float(g.correct_shift_direction.mean())
        summary.append(rec)
    pd.DataFrame(summary).to_csv(IN/"counterfactual_summary.csv",index=False)
    print(f"wrote {len(per)} matched seed rows and {len(summary)} summaries to {IN}")


if __name__=="__main__": main()
