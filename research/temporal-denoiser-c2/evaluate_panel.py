"""Apply the established corrected prescribed-contact evaluator to saved arrays."""
import csv, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"research/prescribed-contact-execution"))
import summarize_prescribed_contact as evaluator

GEN=Path("/disk2/janine/mardm_temporal_denoiser_c2/generation")
OUT=ROOT/"research/temporal-denoiser-c2/results/prescribed"

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--step",type=int,required=True)
    ap.add_argument("--arm",choices=("BASE","A","B","C"),required=True)
    ap.add_argument("--weights",choices=("raw","ema"),required=True)
    a=ap.parse_args();rows=[];confusions=[];events=[];ids=[];frames=[]
    for plan in evaluator.PLANS:
        for seed in evaluator.SEEDS:
            path=GEN/f"step_{a.step:04d}"/f"arm_{a.arm}"/a.weights/plan/f"seed_{seed}.npz"
            with np.load(path,allow_pickle=False) as file:z={k:file[k] for k in file.files}
            result=evaluator.evaluate_motion(a.arm,a.step,plan,seed,z)
            rows.extend(result[0]);confusions.extend(result[1]);events.extend(result[2]);ids.extend(result[3])
            frames.append(evaluator.frame_measurements(a.arm,a.weights,plan,seed,z))
    dest=OUT/f"step_{a.step:04d}"/f"arm_{a.arm}"/a.weights;dest.mkdir(parents=True,exist_ok=True)
    for name,data in (("per_motion.csv",rows),("confusions.csv",confusions),("events.csv",events),("plan_identification.csv",ids)):
        write_csv(dest/name,data)
    packed={}
    for key in frames[0]:
        packed[key]=np.concatenate([f[key].reshape((-1,)+f[key].shape[2:]) if f[key].ndim>2 else f[key].reshape(-1) for f in frames])
    np.savez_compressed(dest/"per_frame_physical.npz",**packed)
    print(f"evaluated {len(evaluator.PLANS)*len(evaluator.SEEDS)} motions: {dest}")

if __name__=="__main__":main()
