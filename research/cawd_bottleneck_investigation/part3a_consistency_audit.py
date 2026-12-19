"""Part 3a: Evaluation consistency audit (checkpoint keys, schedules, pooled+per-motion metrics, paired bootstrap CIs)."""

import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.MARDM import MARDM_models
from utils.motion_process import recover_from_ric
from research.cawd_mardm_baseline.train_cawd_mardm import physical_metrics

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
NATIVE_S2B_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar")
CAWD_RES_DIR = ROOT / "research" / "cawd_mardm_baseline" / "results"
OUT_DIR = ROOT / "research" / "cawd_bottleneck_investigation" / "results"


def per_motion_near_ground(world_list, height_thresh=0.05, fps=20.0):
    foot_idx = [7, 8, 10, 11]
    vals = []
    for w in world_list:
        f = w[:, foot_idx, :]
        v = np.linalg.norm(f[1:, :, [0, 2]] - f[:-1, :, [0, 2]], axis=-1) * fps * 100.0
        h = 0.5 * (f[1:, :, 1] + f[:-1, :, 1])
        m = h < height_thresh
        vals.append(float(v[m].mean()) if m.any() else float("nan"))
    return np.asarray(vals, dtype=np.float64)


def bootstrap_mean_ci(vals, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    valid = vals[np.isfinite(vals)]
    idx = rng.integers(0, len(valid), size=(n_boot, len(valid)))
    means = valid[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def paired_bootstrap_diff_ci(a, b, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "n_paired": int(mask.sum()),
        "mean_diff": float(diff.mean()),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
    }


def load_world_list(npz_path):
    d = np.load(npz_path)
    ric = d["ric"]
    lens = d["lengths"]
    out = []
    for i in range(len(lens)):
        L = int(lens[i])
        t = torch.from_numpy(ric[i, :L].astype(np.float32))
        w = recover_from_ric(t.unsqueeze(0), 22)[0].numpy()
        out.append(w)
    return out, d["motion_ids"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Checkpoint loading audit for Native S2-B
    blob = torch.load(NATIVE_S2B_CKPT, map_location="cpu", weights_only=False)
    model = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="text", prediction="xstart")
    res_raw = model.load_state_dict(blob["mardm"], strict=False)
    res_ema = model.load_state_dict(blob["ema_mardm"], strict=False)

    # 2. Schedule & normalization audit
    nat_mean = np.load(DATA_ROOT / "Mean.npy")[:67]
    nat_std = np.load(DATA_ROOT / "Std.npy")[:67]
    ckpt_audit = {
        "native_s2b_path": str(NATIVE_S2B_CKPT),
        "blob_keys": sorted(list(blob.keys())),
        "raw_missing_keys_count": len(res_raw.missing_keys),
        "raw_missing_keys_sample": list(res_raw.missing_keys)[:10],
        "raw_unexpected_keys_count": len(res_raw.unexpected_keys),
        "raw_unexpected_keys_sample": list(res_raw.unexpected_keys)[:10],
        "ema_missing_keys_count": len(res_ema.missing_keys),
        "ema_unexpected_keys_count": len(res_ema.unexpected_keys),
        "native_mean_norm": float(np.linalg.norm(nat_mean)),
        "native_std_min_med_max": [float(nat_std.min()), float(np.median(nat_std)), float(nat_std.max())],
    }

    # 3. Recompute pooled & per-motion metrics with identical function
    arrays = {
        "native_raw_cfg1.0": OUT_DIR / "native_s2b_raw_gen_cfg1.0.npz",
        "native_raw_cfg4.5": OUT_DIR / "native_s2b_raw_gen_cfg4.5.npz",
        "native_ema_cfg1.0": OUT_DIR / "native_s2b_ema_gen_cfg1.0.npz",
        "native_ema_cfg4.5": OUT_DIR / "native_s2b_ema_gen_cfg4.5.npz",
        "cawd_raw_cfg1.0": CAWD_RES_DIR / "cawd_mardm_raw_gen_cfg1.0.npz",
        "cawd_raw_cfg4.5": CAWD_RES_DIR / "cawd_mardm_raw_gen_cfg4.5.npz",
        "cawd_ema_cfg1.0": CAWD_RES_DIR / "cawd_mardm_gen_cfg1.0.npz",
        "cawd_ema_cfg4.5": CAWD_RES_DIR / "cawd_mardm_gen_cfg4.5.npz",
    }

    recomputed = {}
    pm_ng = {}
    mids_ref = None
    for name, path in arrays.items():
        if not path.exists():
            recomputed[name] = {"error": f"missing {path}"}
            continue
        w_list, mids = load_world_list(path)
        if mids_ref is None:
            mids_ref = mids
        m = physical_metrics(w_list)
        ng_pm = per_motion_near_ground(w_list)
        pm_ng[name] = ng_pm
        recomputed[name] = {
            "n_motions": len(w_list),
            "motion_ids_match_native_raw_cfg1": bool(np.array_equal(mids, mids_ref)),
            "pooled_near_ground_cm_s": m["near_ground_speed_cm_s"]["mean"],
            "pooled_near_ground_sd_cm_s": m["near_ground_speed_cm_s"]["sd"],
            "pooled_near_ground_q50_q90_cm_s": [m["near_ground_speed_cm_s"]["q50"], m["near_ground_speed_cm_s"]["q90"]],
            "per_motion_near_ground_mean_cm_s": float(np.nanmean(ng_pm)),
            "per_motion_near_ground_ci95": bootstrap_mean_ci(ng_pm),
            "root_speed_m_s": m["root_speed_m_s"],
            "whole_body_speed_m_s": m["whole_body_speed_m_s"],
            "foot_jerk_mean_m_s3": m["foot_jerk_mean_m_s3"],
            "cancellation_ratio": m["root_vs_rel_coordination"]["cancellation_ratio"],
        }

    paired_diffs = {}
    for variant in ("raw", "ema"):
        for cfg in ("cfg1.0", "cfg4.5"):
            kn = f"native_{variant}_{cfg}"
            kc = f"cawd_{variant}_{cfg}"
            if kn in pm_ng and kc in pm_ng:
                paired_diffs[f"{kc}_minus_{kn}"] = paired_bootstrap_diff_ci(pm_ng[kc], pm_ng[kn])

    out = {
        "checkpoint_audit": ckpt_audit,
        "recomputed_metrics": recomputed,
        "paired_bootstrap_cawd_minus_native_ng_cm_s": paired_diffs,
    }
    (OUT_DIR / "part3a_consistency_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print("=== PART 3A COMPLETE ===", flush=True)
    print(f"raw missing={ckpt_audit['raw_missing_keys_count']}, unexpected={ckpt_audit['raw_unexpected_keys_count']}", flush=True)
    print(f"ema missing={ckpt_audit['ema_missing_keys_count']}, unexpected={ckpt_audit['ema_unexpected_keys_count']}", flush=True)
    for k, v in paired_diffs.items():
        print(f"  {k}: mean_diff={v['mean_diff']:+.2f} cm/s, CI95={v['ci95']}", flush=True)


if __name__ == "__main__":
    main()
