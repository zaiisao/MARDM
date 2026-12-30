"""Compare trained local mixing enabled/disabled on a fixed +100 plan subset."""
import csv,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"research/prescribed-contact-execution"))
import summarize_prescribed_contact as evaluator

GEN=Path("/disk2/janine/mardm_temporal_denoiser_c2/generation")
PLANS=("02_lift_left_early","03_lift_right_early","04_lift_left_late","05_lift_right_late","08_slide_left","15_walk_left_first")
SEED=2026122901

def main():
    rows=[]
    for arm in ("B","C"):
      for plan in PLANS:
        enabled=GEN/"step_2100"/f"arm_{arm}"/"raw"/plan/f"seed_{SEED}.npz"
        disabled=GEN/"temporal_disabled"/"step_2100"/f"arm_{arm}"/"raw"/plan/f"seed_{SEED}.npz"
        with np.load(enabled,allow_pickle=False) as z:e={k:z[k] for k in z.files}
        with np.load(disabled,allow_pickle=False) as z:d={k:z[k] for k in z.files}
        if e["checkpoint_sha256"].item()!=d["checkpoint_sha256"].item():raise RuntimeError("intervention checkpoint mismatch")
        er=evaluator.evaluate_motion(arm,2100,plan,SEED,e)[0]
        dr=evaluator.evaluate_motion(arm,2100,plan,SEED,d)[0]
        index=lambda data:{tuple(r.get(k) for k in ("foot","readout","level","scope")):r for r in data}
        ei,di=index(er),index(dr)
        for key in sorted(set(ei)&set(di),key=str):
            for metric,value in ei[key].items():
                if isinstance(value,(int,float,np.number)) and not isinstance(value,bool) and metric in di[key]:
                    other=di[key][metric]
                    if isinstance(other,(int,float,np.number)) and np.isfinite(float(value)) and np.isfinite(float(other)):
                        rows.append({"arm":arm,"step":2100,"plan":plan,"seed":SEED,
                            "foot":key[0],"readout":key[1],"level":key[2],"scope":key[3],
                            "metric":metric,"enabled":float(value),"disabled":float(other),
                            "disabled_minus_enabled":float(other)-float(value)})
        delta=e["world"].astype(np.float64)-d["world"].astype(np.float64)
        rows.append({"arm":arm,"step":2100,"plan":plan,"seed":SEED,"foot":"both",
            "readout":"physical","level":"MOTION","scope":"full","metric":"mean_world_abs_difference_m",
            "enabled":0.0,"disabled":float(np.abs(delta).mean()),"disabled_minus_enabled":float(np.abs(delta).mean())})
    out=ROOT/"research/temporal-denoiser-c2/results/temporal_intervention.csv";out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f"rows={len(rows)} output={out}")

if __name__=="__main__":main()
