"""Aggregate the existing corrected per-foot evaluator for this matched pair."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/prescribed-contact-execution"))
import summarize_prescribed_contact as evaluator

BASE = Path("/disk2/janine/mardm_prescribed_contact_physics_comparison")
PANEL = Path("/disk2/janine/mardm_matched_air_height_continuation/eval")
OUT = ROOT / "research/matched-air-height-continuation/results/physical"
STEPS = (2000, 2025, 2050, 2100)
ARMS = ("START", "P0", "P1")
SEEDS = evaluator.SEEDS
PLANS = evaluator.PLANS


def load(arm, step, plan, seed):
    if arm == "START":
        path = BASE / "raw" / "step_2000" / "arm_P" / plan / f"seed_{seed}.npz"
    else:
        path = PANEL / "raw" / f"step_{step:04d}" / f"arm_{arm}" / plan / f"seed_{seed}.npz"
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def block_values(rows, arm, step, level, metric):
    by_seed = {}
    for row in rows:
        if row.get("arm") != arm or row.get("step") != step or row.get("level") != level:
            continue
        value = row.get(metric)
        if value is not None and np.isfinite(value):
            by_seed.setdefault(row["seed"], []).append(float(value))
    return {seed: float(np.mean(values)) for seed, values in by_seed.items()}


def bootstrap_delta(a, b, seed=73001):
    common = sorted(set(a) & set(b))
    if not common:
        return {"n_seed_blocks": 0, "reference_mean": np.nan, "comparison_mean": np.nan,
                "difference": np.nan, "relative_difference_pct": np.nan,
                "ci95_low": np.nan, "ci95_high": np.nan}
    x = np.asarray([a[s] for s in common], dtype=np.float64)
    y = np.asarray([b[s] for s in common], dtype=np.float64)
    d = y - x
    rng = np.random.default_rng(seed)
    sims = d[rng.integers(0, len(d), size=(20000, len(d)))].mean(1)
    return {"n_seed_blocks": len(common), "reference_mean": float(x.mean()),
            "comparison_mean": float(y.mean()), "difference": float(d.mean()),
            "relative_difference_pct": float(100*d.mean()/x.mean()) if abs(x.mean()) > 1e-12 else np.nan,
            "ci95_low": float(np.quantile(sims, .025)), "ci95_high": float(np.quantile(sims, .975))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    per_motion, confusions, events, plan_ids, frames = [], [], [], [], []
    for arm in ARMS:
        steps = (2000,) if arm == "START" else STEPS[1:]
        for step in steps:
            for plan in PLANS:
                for seed in SEEDS:
                    z = load(arm, step, plan, seed)
                    if not np.array_equal(z["states"], np.asarray(PLANS[plan]["states"], dtype=np.int64)):
                        raise RuntimeError(f"prescribed state mismatch: {arm}/{step}/{plan}/{seed}")
                    result = evaluator.evaluate_motion(arm, step, plan, seed, z)
                    for group, target in zip(result, (per_motion, confusions, events, plan_ids)):
                        for row in group:
                            if row.get("level") == "STICK" and row.get("edges", 0):
                                row["incorrectly_airborne_fraction"] = (
                                    row.get("above_tolerance_edge_count", 0) / row["edges"])
                            if row.get("readout") == "P1": row["readout"] = "posterior_trained_prior"
                            elif row.get("readout") == "P2": row["readout"] = "posterior_uniform_prior"
                            target.append(row)
                    frame = evaluator.frame_measurements(arm, "raw", plan, seed, z)
                    frames.append(frame)

    write_csv(OUT / "per_motion.csv", per_motion)
    write_csv(OUT / "confusion_matrices.csv", confusions)
    write_csv(OUT / "events.csv", events)
    write_csv(OUT / "plan_identification.csv", plan_ids)
    np.savez_compressed(OUT / "per_frame_physical_measurements.npz",
        **{key: np.concatenate([item[key].reshape((-1,) + item[key].shape[2:]) if item[key].ndim > 2
                                else item[key].reshape(-1) for item in frames])
           for key in frames[0]})

    metric_levels = {
        "AIR": ("mean_pad_height_m", "mean_height_m", "airborne_fraction",
                "mean_horizontal_support_or_ankle_speed_m_s", "mean_abs_vertical_speed_m_s",
                "matched_both_execution_fraction", "matched_target_above_tolerance_fraction"),
        "STICK": ("mean_horizontal_support_or_ankle_speed_m_s", "net_support_displacement_m",
                  "grounded_fraction", "penetration_fraction", "grounded_support_horizontal_speed_m_s",
                  "incorrectly_airborne_fraction"),
        "SLIDE": ("mean_horizontal_support_or_ankle_speed_m_s", "mean_abs_vertical_speed_m_s",
                  "grounded_fraction", "net_support_displacement_m", "penetration_fraction"),
        "ROOT": ("root_travel_m", "root_horizontal_speed_m_s", "mean_nonfoot_joint_speed_m_s",
                 "root_relative_joint_speed_m_s", "mean_root_relative_joint_range_m"),
    }
    trajectory = []
    for level, metrics in metric_levels.items():
        for metric in metrics:
            values = {arm: {step: block_values(per_motion, arm, step, level, metric)
                            for step in ((2000,) if arm == "START" else STEPS[1:])}
                      for arm in ARMS}
            for step in STEPS:
                for arm in ARMS:
                    if arm == "START" and step != 2000:
                        continue
                    if arm != "START" and step == 2000:
                        continue
                    step_key = 2000 if arm == "START" else step
                    blocks = values[arm][step_key]
                    trajectory.append({"level": level, "metric": metric, "step": step, "arm": arm,
                        "n_seed_blocks": len(blocks), "mean": float(np.mean(list(blocks.values()))) if blocks else np.nan})
            if level == "ROOT" and metric == "root_horizontal_speed_m_s":
                pass
            comparisons = [("P0", 2100, "START", 2000), ("P1", 2100, "START", 2000),
                           ("P1", 2100, "P0", 2100)]
            for arm_b, step_b, arm_a, step_a in comparisons:
                delta = bootstrap_delta(values[arm_a][step_a], values[arm_b][step_b],
                                        73001 + len(trajectory))
                trajectory.append({"level": level, "metric": metric, "comparison": f"{arm_b}-{arm_a}",
                                   "step": step_b, **delta})
    write_csv(OUT / "trajectory_and_paired_differences.csv", trajectory)
    (OUT / "metadata.json").write_text(json.dumps({
        "start": str(BASE / "raw/step_2000/arm_P"), "continuation": str(PANEL / "raw"),
        "training_arm_labels": list(ARMS), "posterior_readouts": ["posterior_trained_prior", "posterior_uniform_prior"],
        "steps": list(STEPS), "plans": list(PLANS), "seeds": list(SEEDS),
        "bootstrap_unit": "matched seed block; all plans and both feet remain together",
        "evaluator": "research/prescribed-contact-execution/summarize_prescribed_contact.py evaluate_motion/frame_measurements",
        "motion_count": 128 + 2 * 3 * 128,
    }, indent=2) + "\n")
    print(f"evaluated {len(per_motion)} per-foot/state rows across shared start and 6 continuation checkpoints")


if __name__ == "__main__":
    main()
