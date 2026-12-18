"""Compute BWDR normalization statistics exclusively from HumanML3D training crops
and record covariance, conditioning, near-zero-variance, and round-trip diagnostics.
"""

import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from utils.bwdr import BWDRNormalizer, bwdr_to_ric, bwdr_to_world_joints, ric_to_bwdr
from utils.motion_process import recover_from_ric


def main():
    data_root = Path("/disk4/jaehoon/HumanML3D")
    motion_dir = data_root / "new_joint_vecs"
    out_dir = ROOT / "research" / "bwdr_ae_pilot" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ids = [line.strip() for line in (data_root / "train.txt").read_text().splitlines() if line.strip()]
    val_ids = [line.strip() for line in (data_root / "val.txt").read_text().splitlines() if line.strip()]

    window_size = 64
    block_size = 4
    rng = np.random.default_rng(3407)

    # Accumulate exact first/second moments in float64 across deterministic training crops
    # (up to 4 non-overlapping or random crops per training sequence to cover the full training split cleanly)
    sum_global = np.zeros(67, dtype=np.float64)
    sq_global = np.zeros(67, dtype=np.float64)
    n_global = 0

    sum_phase = np.zeros((2, 67), dtype=np.float64)
    sq_phase = np.zeros((2, 67), dtype=np.float64)
    n_phase = np.zeros(2, dtype=np.int64)

    native_sum = np.zeros(67, dtype=np.float64)
    native_sq = np.zeros(67, dtype=np.float64)

    # Sample up to 20,000 frames for covariance/condition-number estimation
    cov_samples_disp = []
    cov_samples_anch = []
    cov_samples_nat = []

    is_anch = (np.arange(window_size) % block_size) == (block_size - 1)
    is_disp = ~is_anch

    used_motions = 0
    for mid in train_ids:
        fpath = motion_dir / f"{mid}.npy"
        if not fpath.exists():
            continue
        arr = np.load(fpath)[:, :67]
        if arr.shape[0] < window_size:
            continue
        used_motions += 1
        max_start = arr.shape[0] - window_size
        n_crops = min(3, max(1, arr.shape[0] // window_size))
        starts = rng.integers(0, max_start + 1, size=n_crops) if max_start > 0 else [0]
        crops = np.stack([arr[s : s + window_size] for s in starts], axis=0)
        with torch.no_grad():
            bwdr = ric_to_bwdr(torch.from_numpy(crops).double(), block_size=block_size).numpy()

        native_sum += crops.reshape(-1, 67).sum(axis=0)
        native_sq += (crops.reshape(-1, 67) ** 2).sum(axis=0)

        bwdr_flat = bwdr.reshape(-1, 67)
        sum_global += bwdr_flat.sum(axis=0)
        sq_global += (bwdr_flat ** 2).sum(axis=0)
        n_global += bwdr_flat.shape[0]

        disp_flat = bwdr[:, is_disp, :].reshape(-1, 67)
        anch_flat = bwdr[:, is_anch, :].reshape(-1, 67)
        sum_phase[0] += disp_flat.sum(axis=0)
        sq_phase[0] += (disp_flat ** 2).sum(axis=0)
        n_phase[0] += disp_flat.shape[0]
        sum_phase[1] += anch_flat.sum(axis=0)
        sq_phase[1] += (anch_flat ** 2).sum(axis=0)
        n_phase[1] += anch_flat.shape[0]

        if len(cov_samples_disp) < 400:
            cov_samples_disp.append(disp_flat[:48])
            cov_samples_anch.append(anch_flat[:16])
            cov_samples_nat.append(crops[0])

    global_mean = (sum_global / n_global).astype(np.float32)
    global_std = np.sqrt(np.maximum(sq_global / n_global - (sum_global / n_global) ** 2, 1e-12)).astype(np.float32)

    phase_mean = (sum_phase / n_phase[:, None]).astype(np.float32)
    phase_std = np.sqrt(
        np.maximum(sq_phase / n_phase[:, None] - (sum_phase / n_phase[:, None]) ** 2, 1e-12)
    ).astype(np.float32)

    native_mean = (native_sum / n_global).astype(np.float32)
    native_std = np.sqrt(np.maximum(native_sq / n_global - (native_sum / n_global) ** 2, 1e-12)).astype(np.float32)

    np.savez(
        out_dir / "bwdr_stats.npz",
        global_mean=global_mean,
        global_std=global_std,
        phase_mean=phase_mean,
        phase_std=phase_std,
        native_crop_mean=native_mean,
        native_crop_std=native_std,
    )

    # Conditioning & covariance diagnostics
    def cov_diag(X, s_vec):
        Xc = (X - X.mean(axis=0, keepdims=True)) / np.maximum(s_vec[None], 1e-6)
        C = np.cov(Xc, rowvar=False)
        sv = np.linalg.svd(C, compute_uv=False)
        return {
            "cond": float(sv[0] / max(sv[-1], 1e-12)),
            "max_sv": float(sv[0]),
            "min_sv": float(sv[-1]),
        }

    X_disp = np.concatenate(cov_samples_disp, axis=0)
    X_anch = np.concatenate(cov_samples_anch, axis=0)
    X_nat = np.concatenate(cov_samples_nat, axis=0)

    # Round-trip & numerical amplification check on 64 validation crops
    val_crops = []
    for mid in val_ids[:120]:
        fpath = motion_dir / f"{mid}.npy"
        if not fpath.exists():
            continue
        arr = np.load(fpath)[:, :67]
        if arr.shape[0] >= window_size:
            val_crops.append(arr[:window_size])
        if len(val_crops) >= 64:
            break
    val_t = torch.from_numpy(np.stack(val_crops, axis=0)).float()
    norm_phase = BWDRNormalizer(phase_mean, phase_std, block_size=block_size, phase_specific=True)
    norm_global = BWDRNormalizer(global_mean, global_std, block_size=block_size, phase_specific=False)

    with torch.no_grad():
        bwdr_v = ric_to_bwdr(val_t)
        # Round-trip through float32 normalization
        rt_phase = norm_phase.denormalize(norm_phase.normalize(bwdr_v))
        rt_global = norm_global.denormalize(norm_global.normalize(bwdr_v))
        ric_rt_phase = bwdr_to_ric(rt_phase)
        w_ref = recover_from_ric(val_t, 22)
        w_rt_phase = bwdr_to_world_joints(rt_phase)

        # Numerical amplification: add 1e-3 unit-std Gaussian noise in normalized space -> measure world error
        eps = torch.randn_like(bwdr_v) * 1e-3
        w_pert_phase = bwdr_to_world_joints(norm_phase.denormalize(norm_phase.normalize(bwdr_v) + eps))
        w_pert_global = bwdr_to_world_joints(norm_global.denormalize(norm_global.normalize(bwdr_v) + eps))
        amp_phase = float((w_pert_phase - w_rt_phase).square().mean().sqrt().item() / 1e-3)
        amp_global = float((w_pert_global - bwdr_to_world_joints(rt_global)).square().mean().sqrt().item() / 1e-3)

    diag = {
        "train_motions_used": used_motions,
        "total_frames_global": int(n_global),
        "total_frames_disp": int(n_phase[0]),
        "total_frames_anch": int(n_phase[1]),
        "near_zero_var_channels_lt_1e-2": {
            "global": np.where(global_std < 1e-2)[0].tolist(),
            "disp_phase": np.where(phase_std[0] < 1e-2)[0].tolist(),
            "anch_phase": np.where(phase_std[1] < 1e-2)[0].tolist(),
            "native": np.where(native_std < 1e-2)[0].tolist(),
        },
        "std_summary": {
            "disp_root_h_std": float(phase_std[0, 3]),
            "anch_root_h_std": float(phase_std[1, 3]),
            "disp_joints_mean_std": float(phase_std[0, 4:].mean()),
            "anch_joints_mean_std": float(phase_std[1, 4:].mean()),
            "global_min_std": float(global_std.min()),
            "disp_min_std": float(phase_std[0].min()),
            "anch_min_std": float(phase_std[1].min()),
        },
        "covariance_conditioning_standardized": {
            "bwdr_disp_phase_norm": cov_diag(X_disp, phase_std[0]),
            "bwdr_anch_phase_norm": cov_diag(X_anch, phase_std[1]),
            "bwdr_disp_global_norm": cov_diag(X_disp, global_std),
            "bwdr_anch_global_norm": cov_diag(X_anch, global_std),
            "native_ric": cov_diag(X_nat, native_std),
        },
        "roundtrip_float32": {
            "phase_norm_feature_max_err": float((rt_phase - bwdr_v).abs().max().item()),
            "global_norm_feature_max_err": float((rt_global - bwdr_v).abs().max().item()),
            "phase_norm_ric_max_err": float((ric_rt_phase - val_t).abs().max().item()),
            "phase_norm_world_rmse": float((w_rt_phase - w_ref).square().mean().sqrt().item()),
        },
        "noise_amplification_world_rmse_per_unit_norm_eps": {
            "phase_specific_norm": amp_phase,
            "global_norm": amp_global,
        },
    }
    (out_dir / "bwdr_stats_diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n")
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
