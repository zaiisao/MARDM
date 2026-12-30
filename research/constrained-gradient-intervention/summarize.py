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
                rows.extend(csv.DictReader(f))
    return rows


def source_bootstrap(values, seed=7319, draws=5000):
    """Mean and percentile interval, resampling source means (not blocks)."""
    vals = np.asarray(values, dtype=np.float64)
    if not len(vals): return None, None, None
    rng = np.random.default_rng(seed)
    sims = np.asarray([rng.choice(vals, len(vals), replace=True).mean() for _ in range(draws)])
    return float(vals.mean()), float(np.quantile(sims, .025)), float(np.quantile(sims, .975))


def summarize_targets(rows, output):
    # Freeze one category per row and average repeated feet/blocks/replicas inside
    # each source before source-level uncertainty calculations.
    for row in rows:
        row["state"] = int(row["state"])
        row["category_preupdate"] = row["category_preupdate"]
        row["improvement_m_s"] = -float(row.get("actual_speed_error_change_m_s", row.get("speed_error_change_m_s", 0.0)))
        row["split"] = "heldout" if "training_replicate" in row else "training"
        row["replicate"] = int(row.get("training_replicate", row.get("replicate", -1)))
        row["source_id"] = int(row["source_id"])
        row["family"] = "AIR" if row["state"] == 0 else ("SLIDE" if row["state"] in (2, 4, 6) else "OTHER")
    grouped = {}
    for row in rows:
        if row["family"] == "OTHER": continue
        key=(row["split"],row["replicate"],row["arm"],row["family"],row["category_preupdate"],row["source_id"])
        grouped.setdefault(key,[]).append(row["improvement_m_s"])
    src = {k:float(np.mean(v)) for k,v in grouped.items()}
    cells=sorted({k[:5] for k in src})
    out=[]
    for cell in cells:
        split,rep,arm,fam,cat=cell
        vals=[v for k,v in src.items() if k[:5]==cell]
        mean,lo,hi=source_bootstrap(vals,seed=7319+rep)
        row={"split":split,"training_replicate":rep,"arm":arm,"family":fam,"preupdate_category":cat,"sources":len(vals),"source_mean_error_improvement_m_s":mean,"source_bootstrap_low_m_s":lo,"source_bootstrap_high_m_s":hi,"fraction_sources_improved":float(np.mean(np.asarray(vals)>0)) if vals else None}
        # Paired source-level change relative to ordinary and magnitude-matched.
        for other,label in (("ordinary","vs_ordinary"),("magnitude_matched_ordinary","vs_magnitude_matched")):
            diffs=[]
            for sid in sorted(k[5] for k in src if k[:5]==(split,rep,other,fam,cat)):
                ka=(split,rep,arm,fam,cat,sid); ko=(split,rep,other,fam,cat,sid)
                if ka in src and ko in src: diffs.append(src[ka]-src[ko])
            dm,dl,dh=source_bootstrap(diffs,seed=9931+rep)
            row[label+"_paired_sources"]=len(diffs);row[label+"_paired_mean_m_s"]=dm;row[label+"_paired_low_m_s"]=dl;row[label+"_paired_high_m_s"]=dh
        out.append(row)
    fields=list(out[0]) if out else ["split","training_replicate","arm","family","preupdate_category","sources"]
    with output.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(out)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--server-dir",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    paths=list(a.server_dir.rglob("constrained_targets_*.csv"))+list(a.server_dir.rglob("heldout_targets_*.csv"))
    summarize_targets(read_rows(paths),a.out/"source_clustered_target_summary.csv")


if __name__=="__main__": main()
