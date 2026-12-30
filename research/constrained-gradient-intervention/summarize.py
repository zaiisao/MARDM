"""Summarize frozen constrained-displacement target CSVs by source motion."""

import argparse
import csv
from pathlib import Path

import numpy as np


def read_rows(paths):
    rows = []
    for path in paths:
        if path.exists():
            with path.open(newline="") as f:
                for row in csv.DictReader(f):
                    row["artifact_condition"] = "12" if "motion9581_t12" in str(path) else "mixed"
                    rows.append(row)
    return rows


def source_bootstrap(values, seed=7319, draws=5000):
    """Mean and percentile interval, resampling source means (not blocks)."""
    vals = np.asarray(values, dtype=np.float64)
    if not len(vals): return None, None, None
    rng = np.random.default_rng(seed)
    sims = vals[rng.integers(0, len(vals), size=(draws, len(vals)))].mean(axis=1)
    return float(vals.mean()), float(np.quantile(sims, .025)), float(np.quantile(sims, .975))


def summarize_targets(rows, output):
    # Freeze one category per row and average repeated feet/blocks/replicas inside
    # each source before source-level uncertainty calculations.
    for row in rows:
        row["state"] = int(row["state"])
        row["category_preupdate"] = row["category_preupdate"]
        row["improvement_m_s"] = -float(row.get("actual_speed_error_change_m_s", row.get("speed_error_change_m_s", 0.0)))
        row["split"] = "heldout" if "training_replicate" in row else row.get("split", "training")
        row["replicate"] = int(row.get("training_replicate", row.get("replicate", -1)))
        row["source_id"] = int(row["source_id"])
        row["condition"] = row.get("condition") or row.get("artifact_condition", "mixed")
        row["family"] = "AIR" if row["state"] == 0 else ("SLIDE" if row["state"] in (2, 4, 6) else "OTHER")
        row["block_length"] = "single_edge" if int(row.get("edges", 0)) == 1 else "multi_edge"
    grouped = {}
    for row in rows:
        if row["family"] == "OTHER": continue
        for length in ("all", row["block_length"]):
            key=(row["split"],row["replicate"],row["condition"],row["arm"],row["family"],row["category_preupdate"],length,row["source_id"])
            grouped.setdefault(key,[]).append(row["improvement_m_s"])
    src = {k:float(np.mean(v)) for k,v in grouped.items()}
    cells=sorted({k[:7] for k in src})
    out=[]
    for cell in cells:
        split,rep,condition,arm,fam,cat,block_length=cell
        vals=[v for k,v in src.items() if k[:7]==cell]
        mean,lo,hi=source_bootstrap(vals,seed=7319+rep)
        row={"split":split,"training_replicate":rep,"condition":condition,"arm":arm,"family":fam,"preupdate_category":cat,"block_length":block_length,"sources":len(vals),"source_mean_error_improvement_m_s":mean,"source_bootstrap_low_m_s":lo,"source_bootstrap_high_m_s":hi,"fraction_sources_improved":float(np.mean(np.asarray(vals)>0)) if vals else None}
        # Paired source-level change relative to ordinary and magnitude-matched.
        for other,label in (("ordinary","vs_ordinary"),("magnitude_matched_ordinary","vs_magnitude_matched")):
            diffs=[]
            for sid in sorted(k[7] for k in src if k[:7]==(split,rep,condition,other,fam,cat,block_length)):
                ka=(split,rep,condition,arm,fam,cat,block_length,sid); ko=(split,rep,condition,other,fam,cat,block_length,sid)
                if ka in src and ko in src: diffs.append(src[ka]-src[ko])
            dm,dl,dh=source_bootstrap(diffs,seed=9931+rep)
            row[label+"_paired_sources"]=len(diffs);row[label+"_paired_mean_m_s"]=dm;row[label+"_paired_low_m_s"]=dl;row[label+"_paired_high_m_s"]=dh
        out.append(row)
    fields=list(out[0]) if out else ["split","training_replicate","condition","arm","family","preupdate_category","block_length","sources"]
    with output.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(out)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--server-dir",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    paths=[]
    for name in ("train_r0_fixed", "train_r1_fixed", "train_r2_fixed", "val_r3_fixed", "motion9581_t12", "heldout_r0", "heldout_r1", "heldout_r2"):
        paths.extend((a.server_dir/name).glob("constrained_targets_*.csv"))
        paths.extend((a.server_dir/name).glob("heldout_targets_*.csv"))
    summarize_targets(read_rows(paths),a.out/"source_clustered_target_summary.csv")


if __name__=="__main__": main()
