"""Export unnormalized BWDR reference and B_bwdr_step2000 AE predictions on the 128-motion validation panel."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from utils.bwdr import BWDRNormalizer, bwdr_to_world_joints, ric_to_bwdr
from utils.motion_process import recover_from_ric

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
STATS_PATH = ROOT / "research" / "bwdr_ae_pilot" / "results" / "bwdr_stats.npz"
CKPT_PATH = Path("/disk4/jaehoon/bwdr_ae_pilot_20261219/B_bwdr_step2000.pt")
SUMMARY_PATH = ROOT / "research" / "bwdr_ae_pilot" / "results" / "ae_pilot_summary.json"
OUT_NPZ = ROOT / "research" / "bwdr_ae_pilot" / "results" / "bwdr_ae_predictions.npz"

FPS = 20.0
FEET_IDX = [7, 8, 10, 11]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    summary = json.loads(SUMMARY_PATH.read_text())
    expected_sha = summary["checkpoints"]["B_bwdr"]["sha256"]
    actual_sha = sha256(CKPT_PATH)
    assert actual_sha == expected_sha, f"Checkpoint SHA mismatch: {actual_sha} != {expected_sha}"

    val_ids_all = [l.strip() for l in (DATA_ROOT / "val.txt").read_text().splitlines() if l.strip()]
    eval_ids = []
    eval_motions = []
    for mid in val_ids_all:
        p = DATA_ROOT / "new_joint_vecs" / f"{mid}.npy"
        if not p.exists():
            continue
        arr = np.load(p)[:, :67].astype(np.float32)
        if arr.shape[0] >= 64:
            eval_ids.append(mid)
            eval_motions.append(arr)
        if len(eval_ids) >= 128:
            break
    assert len(eval_ids) == 128

    stats = np.load(STATS_PATH)
    bwdr_norm = BWDRNormalizer(stats["phase_mean"], stats["phase_std"], block_size=4, phase_specific=True).to(device)

    ae = AE_models["AE_Model"](input_width=67).to(device).eval()
    blob = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    ae.load_state_dict(blob["ae"], strict=True)

    N = len(eval_ids)
    T_max = 196
    ref_arr = np.zeros((N, T_max, 67), dtype=np.float32)
    pred_arr = np.zeros((N, T_max, 67), dtype=np.float32)
    lengths = np.zeros((N,), dtype=np.int32)

    vel_int_list, vel_bnd_list = [], []
    stick_int_list, stick_bnd_list = [], []

    with torch.no_grad():
        for i, (mid, raw_np) in enumerate(zip(eval_ids, eval_motions)):
            T = (min(raw_np.shape[0], 196) // 4) * 4
            lengths[i] = T
            raw_t = torch.from_numpy(raw_np[:T]).unsqueeze(0).to(device)
            y_ref = ric_to_bwdr(raw_t, block_size=4)
            y_norm = bwdr_norm.normalize(y_ref)
            pred_norm = ae(y_norm)
            y_pred = bwdr_norm.denormalize(pred_norm)

            ref_arr[i, :T] = y_ref[0].cpu().numpy()
            pred_arr[i, :T] = y_pred[0].cpu().numpy()

            ref_w = recover_from_ric(raw_t, 22)[0].cpu().numpy()
            pred_w = bwdr_to_world_joints(y_pred, block_size=4)[0].cpu().numpy()

            ref_vel = np.diff(ref_w, axis=0) * FPS
            pred_vel = np.diff(pred_w, axis=0) * FPS
            vel_err = np.linalg.norm((pred_vel - ref_vel)[:, FEET_IDX], axis=-1)

            is_bnd = ((np.arange(T - 1) + 1) % 4) == 0
            is_int = ~is_bnd
            vel_int_list.append(vel_err[is_int].reshape(-1))
            vel_bnd_list.append(vel_err[is_bnd].reshape(-1))

            ref_foot_y = np.minimum(ref_w[:-1, FEET_IDX, 1], ref_w[1:, FEET_IDX, 1])
            ref_foot_spd_xz = np.linalg.norm(ref_vel[:, FEET_IDX][:, :, [0, 2]], axis=-1)
            stick_mask = (ref_foot_y < 0.08) & (ref_foot_spd_xz < 0.05)
            pred_foot_spd_xz_cm = np.linalg.norm(pred_vel[:, FEET_IDX][:, :, [0, 2]], axis=-1) * 100.0
            if np.any(stick_mask & is_int[:, None]):
                stick_int_list.append(pred_foot_spd_xz_cm[stick_mask & is_int[:, None]])
            if np.any(stick_mask & is_bnd[:, None]):
                stick_bnd_list.append(pred_foot_spd_xz_cm[stick_mask & is_bnd[:, None]])

    np.savez_compressed(
        OUT_NPZ,
        reference=ref_arr,
        prediction=pred_arr,
        lengths=lengths,
        motion_ids=np.asarray(eval_ids),
    )

    repro = {
        "foot_vel_rmse_interior_m_s": float(np.sqrt(np.mean(np.concatenate(vel_int_list) ** 2))),
        "foot_vel_rmse_boundary_m_s": float(np.sqrt(np.mean(np.concatenate(vel_bnd_list) ** 2))),
        "sticking_mean_interior_cm_s": float(np.concatenate(stick_int_list).mean()),
        "sticking_mean_boundary_cm_s": float(np.concatenate(stick_bnd_list).mean()),
        "npz_path": str(OUT_NPZ),
        "npz_size_mb": float(OUT_NPZ.stat().st_size / (1024 * 1024)),
    }
    print(json.dumps(repro, indent=2))


if __name__ == "__main__":
    main()
