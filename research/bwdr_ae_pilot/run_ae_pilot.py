"""Controlled matched-budget AE pilot: Native 67D RIC vs BWDR 67D.

Matches source motions, crop indices, batch order, random seed, initial AE weights,
architecture, optimizer, warmup LR schedule, and update budget (2,000 updates).
Also evaluates the pretrained Native AE checkpoint as an additional reference.
"""

import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from utils.bwdr import BWDRNormalizer, bwdr_to_ric, bwdr_to_world_joints, ric_to_bwdr
from utils.motion_process import recover_from_ric, recover_root_rot_pos, t2m_kinematic_chain

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
PRETRAINED_AE = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
STATS_PATH = ROOT / "research" / "bwdr_ae_pilot" / "results" / "bwdr_stats.npz"
OUT_DIR = ROOT / "research" / "bwdr_ae_pilot" / "results"
CKPT_OUT = Path("/disk4/jaehoon/bwdr_ae_pilot_20261219")

SEED = 3407
BATCH_SIZE = 256
WINDOW_SIZE = 64
N_UPDATES = 2000
WARMUP_ITER = 2000
LR = 2e-4
EVAL_EVERY = 200
FPS = 20.0
FEET_IDX = [7, 8, 10, 11]
UPPER_IDX = list(range(12, 22))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_split_motions(split_file: Path, min_len: int = WINDOW_SIZE):
    ids = [l.strip() for l in split_file.read_text().splitlines() if l.strip()]
    motions = []
    kept_ids = []
    for mid in ids:
        p = DATA_ROOT / "new_joint_vecs" / f"{mid}.npy"
        if not p.exists():
            continue
        arr = np.load(p)[:, :67].astype(np.float32)
        if arr.shape[0] >= min_len:
            motions.append(arr)
            kept_ids.append(mid)
    return kept_ids, motions


def sample_batch_indices(motions, n_batches: int, batch_size: int, window_size: int, rng: np.random.Generator):
    n_mot = len(motions)
    batches = []
    for _ in range(n_batches):
        m_ids = rng.integers(0, n_mot, size=batch_size)
        starts = np.array([rng.integers(0, motions[m].shape[0] - window_size + 1) for m in m_ids], dtype=np.int64)
        batches.append((m_ids, starts))
    return batches


def train_arm(
    arm_name: str,
    init_state: dict,
    train_motions: list,
    val_motions: list,
    val_batches: list,
    train_batches: list,
    native_mean_t: torch.Tensor,
    native_std_t: torch.Tensor,
    bwdr_norm: BWDRNormalizer,
    device: torch.device,
):
    print(f"\n=== Training AE Arm: {arm_name} ({N_UPDATES} updates) ===", flush=True)
    ae = AE_models["AE_Model"](input_width=67).to(device)
    ae.load_state_dict({k: v.clone() for k, v in init_state.items()})
    optimizer = torch.optim.AdamW(ae.parameters(), lr=LR, betas=(0.9, 0.99), weight_decay=0.0)
    criterion = nn.SmoothL1Loss()

    history = []
    t0 = time.time()

    def make_batch(motions_src, m_ids, starts):
        raw = np.stack([motions_src[m][s : s + WINDOW_SIZE] for m, s in zip(m_ids, starts)], axis=0)
        raw_t = torch.from_numpy(raw).to(device)
        if arm_name == "A_native":
            return (raw_t - native_mean_t) / native_std_t
        elif arm_name == "B_bwdr":
            return bwdr_norm.normalize(ric_to_bwdr(raw_t, block_size=4))
        raise ValueError(arm_name)

    def eval_val():
        ae.eval()
        recs, exps, tots = [], [], []
        with torch.no_grad():
            for m_ids, starts in val_batches:
                x = make_batch(val_motions, m_ids, starts)
                pred = ae(x)
                lr_v = criterion(pred, x)
                le_v = criterion(pred[..., 4:67], x[..., 4:67])
                recs.append(float(lr_v.item()))
                exps.append(float(le_v.item()))
                tots.append(float((lr_v + le_v).item()))
        return float(np.mean(tots)), float(np.mean(recs)), float(np.mean(exps))

    vt, vr, ve = eval_val()
    history.append({"step": 0, "train_loss": None, "val_loss": vt, "val_rec": vr, "val_exp": ve})
    print(f"  step=0: val_loss={vt:.5f} (rec={vr:.5f}, exp={ve:.5f})", flush=True)

    for step in range(1, N_UPDATES + 1):
        ae.train()
        cur_lr = LR * min(1.0, float(step) / float(WARMUP_ITER))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        m_ids, starts = train_batches[step - 1]
        x = make_batch(train_motions, m_ids, starts)
        pred = ae(x)
        loss_rec = criterion(pred, x)
        loss_exp = criterion(pred[..., 4:67], x[..., 4:67])
        loss = loss_rec + loss_exp

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % EVAL_EVERY == 0 or step == N_UPDATES:
            vt, vr, ve = eval_val()
            history.append({
                "step": step,
                "train_loss": float(loss.item()),
                "train_rec": float(loss_rec.item()),
                "train_exp": float(loss_exp.item()),
                "val_loss": vt,
                "val_rec": vr,
                "val_exp": ve,
                "lr": cur_lr,
            })
            print(
                f"  step={step:4d}: train={loss.item():.5f}, val={vt:.5f} (rec={vr:.5f}, exp={ve:.5f}), elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_OUT / f"{arm_name}_step{N_UPDATES}.pt"
    torch.save({"ae": ae.state_dict(), "step": N_UPDATES, "arm": arm_name}, ckpt_path)
    return ae, history, ckpt_path


def decode_arm_to_physical(
    arm_name: str,
    ae: nn.Module,
    raw_ric: torch.Tensor,
    native_mean_t: torch.Tensor,
    native_std_t: torch.Tensor,
    bwdr_norm: BWDRNormalizer,
):
    """Encode and decode a single [1, T, 67] motion (T divisible by 4) -> (world_joints [T,22,3], ric [T,67], latents [N,512])."""
    with torch.no_grad():
        if arm_name in ("A_native", "Ref_pretrained_native"):
            x_norm = (raw_ric - native_mean_t) / native_std_t
            z = ae.encode(x_norm)
            pred_norm = ae.decode(z)
            pred_ric = pred_norm * native_std_t + native_mean_t
            pred_world = recover_from_ric(pred_ric, 22)
        elif arm_name == "B_bwdr":
            y = ric_to_bwdr(raw_ric, block_size=4)
            y_norm = bwdr_norm.normalize(y)
            z = ae.encode(y_norm)
            pred_norm = ae.decode(z)
            pred_bwdr = bwdr_norm.denormalize(pred_norm)
            pred_ric = bwdr_to_ric(pred_bwdr, block_size=4)
            pred_world = bwdr_to_world_joints(pred_bwdr, block_size=4)
        else:
            raise ValueError(arm_name)
    return pred_world[0], pred_ric[0], z[0].transpose(0, 1)  # [T,22,3], [T,67], [N,512]


def evaluate_physical_metrics(
    arm_name: str,
    ae: nn.Module,
    eval_ids: list,
    eval_motions: list,
    native_mean_t: torch.Tensor,
    native_std_t: torch.Tensor,
    bwdr_norm: BWDRNormalizer,
    device: torch.device,
):
    ae.eval()
    per_motion = []
    all_stick_speeds = []
    all_stick_int = []
    all_stick_bnd = []
    all_vel_err_int = []
    all_vel_err_bnd = []
    latents_list = []
    block_root_vel_list = []
    block_foot_vel_list = []
    block_joint_disp_list = []

    for mid, raw_np in zip(eval_ids, eval_motions):
        T = (min(raw_np.shape[0], 196) // 4) * 4
        if T < 16:
            continue
        raw_t = torch.from_numpy(raw_np[:T]).unsqueeze(0).to(device)
        with torch.no_grad():
            ref_world = recover_from_ric(raw_t, 22)[0].cpu().numpy()
            ref_quat, ref_root = recover_root_rot_pos(raw_t)
            ref_yaw = torch.cumsum(
                torch.cat((raw_t.new_zeros((1, 1)), raw_t[:, :-1, 0]), dim=1), dim=1
            )[0].cpu().numpy() * 2.0

        pred_world_t, pred_ric_t, lat_t = decode_arm_to_physical(
            arm_name, ae, raw_t, native_mean_t, native_std_t, bwdr_norm
        )
        pred_world = pred_world_t.cpu().numpy()
        with torch.no_grad():
            pred_yaw = torch.cumsum(
                torch.cat((pred_ric_t.new_zeros((1,)), pred_ric_t[:-1, 0]), dim=0), dim=0
            ).cpu().numpy() * 2.0

        # Velocities (m/s) and accelerations (m/s^2)
        ref_vel = np.diff(ref_world, axis=0) * FPS
        pred_vel = np.diff(pred_world, axis=0) * FPS
        vel_err = pred_vel - ref_vel  # [T-1, 22, 3]

        ref_acc = np.diff(ref_vel, axis=0) * FPS
        pred_acc = np.diff(pred_vel, axis=0) * FPS
        ref_jerk = np.diff(ref_world, n=3, axis=0)
        pred_jerk = np.diff(pred_world, n=3, axis=0)

        # Root-relative velocities
        ref_rel = ref_world[:, 1:] - ref_world[:, :1]
        pred_rel = pred_world[:, 1:] - pred_world[:, :1]
        rel_vel_rmse = float(np.sqrt(np.mean((np.diff(pred_rel, axis=0) * FPS - np.diff(ref_rel, axis=0) * FPS) ** 2)))

        # Wrapped heading error
        yaw_diff = np.arctan2(np.sin(pred_yaw - ref_yaw), np.cos(pred_yaw - ref_yaw))

        # Interior vs boundary edge indices (edge t is between frame t and t+1)
        is_bnd = ((np.arange(T - 1) + 1) % 4) == 0
        is_int = ~is_bnd

        foot_vel_err_all = np.linalg.norm(vel_err[:, FEET_IDX], axis=-1)  # [T-1, 4]
        all_vel_err_int.append(foot_vel_err_all[is_int].reshape(-1))
        all_vel_err_bnd.append(foot_vel_err_all[is_bnd].reshape(-1))

        # Reference-derived grounded / sticking foot masks (using reference height & speed)
        ref_foot_y = np.minimum(ref_world[:-1, FEET_IDX, 1], ref_world[1:, FEET_IDX, 1])
        ref_foot_spd_xz = np.linalg.norm(ref_vel[:, FEET_IDX][:, :, [0, 2]], axis=-1)
        grounded_mask = (ref_foot_y < 0.08) & (ref_foot_spd_xz < 0.15)
        sticking_mask = (ref_foot_y < 0.08) & (ref_foot_spd_xz < 0.05)

        pred_foot_spd_xz_cm = np.linalg.norm(pred_vel[:, FEET_IDX][:, :, [0, 2]], axis=-1) * 100.0
        if np.any(sticking_mask):
            all_stick_speeds.append(pred_foot_spd_xz_cm[sticking_mask])
            if np.any(sticking_mask & is_int[:, None]):
                all_stick_int.append(pred_foot_spd_xz_cm[sticking_mask & is_int[:, None]])
            if np.any(sticking_mask & is_bnd[:, None]):
                all_stick_bnd.append(pred_foot_spd_xz_cm[sticking_mask & is_bnd[:, None]])

        grounded_slip = float(pred_foot_spd_xz_cm[grounded_mask].mean()) if np.any(grounded_mask) else float("nan")
        swing_mask = ~grounded_mask
        swing_spd = float(np.linalg.norm(pred_vel[:, FEET_IDX], axis=-1)[swing_mask].mean()) if np.any(swing_mask) else float("nan")

        # Penetration (world foot y < 0)
        foot_y = pred_world[:, FEET_IDX, 1]
        pen_depth = np.maximum(0.0, -foot_y)

        # Movement preservation
        root_spd_pred = np.linalg.norm(pred_vel[:, 0, [0, 2]], axis=-1)
        root_travel_pred = float((root_spd_pred / FPS).sum())
        upper_spd_pred = float(np.linalg.norm(pred_vel[:, UPPER_IDX], axis=-1).mean())
        all_joint_spd_pred = float(np.linalg.norm(pred_vel[:, 1:], axis=-1).mean())

        row = {
            "motion_id": mid,
            "frames": T,
            "world_pos_rmse_m": float(np.sqrt(np.mean((pred_world - ref_world) ** 2))),
            "root_xz_err_m": float(np.sqrt(np.mean((pred_world[:, 0, [0, 2]] - ref_world[:, 0, [0, 2]]) ** 2))),
            "root_3d_err_m": float(np.sqrt(np.mean((pred_world[:, 0] - ref_world[:, 0]) ** 2))),
            "root_heading_rmse_rad": float(np.sqrt(np.mean(yaw_diff ** 2))),
            "root_vel_rmse_m_s": float(np.sqrt(np.mean(vel_err[:, 0] ** 2))),
            "root_rel_vel_rmse_m_s": rel_vel_rmse,
            "feet_world_vel_rmse_m_s": float(np.sqrt(np.mean(vel_err[:, FEET_IDX] ** 2))),
            "nonroot_world_vel_rmse_m_s": float(np.sqrt(np.mean(vel_err[:, 1:] ** 2))),
            "acc_rmse_m_s2": float(np.sqrt(np.mean((pred_acc - ref_acc) ** 2))),
            "jerk_ratio": float(np.linalg.norm(pred_jerk) / max(np.linalg.norm(ref_jerk), 1e-8)),
            "grounded_slip_cm_s": grounded_slip,
            "foot_pen_mean_m": float(pen_depth.mean()),
            "foot_pen_frac": float((foot_y < 0.0).mean()),
            "root_travel_m": root_travel_pred,
            "root_speed_m_s": float(root_spd_pred.mean()),
            "swing_foot_speed_m_s": swing_spd,
            "upper_body_speed_m_s": upper_spd_pred,
            "overall_joint_speed_m_s": all_joint_spd_pred,
        }
        per_motion.append(row)

        # Latent probe targets per 4-frame block (interior 3 transitions per block)
        n_blk = T // 4
        lat_np = lat_t.cpu().numpy()[:n_blk]
        latents_list.append(lat_np)
        ref_blk = ref_world.reshape(n_blk, 4, 22, 3)
        blk_disp = np.diff(ref_blk, axis=1)  # [n_blk, 3, 22, 3]
        block_root_vel_list.append((blk_disp[:, :, 0, [0, 2]] * FPS).mean(axis=1))  # [n_blk, 2]
        block_foot_vel_list.append((blk_disp[:, :, FEET_IDX, :] * FPS).mean(axis=1).reshape(n_blk, 12))
        block_joint_disp_list.append((blk_disp[:, :, 1:, :] * FPS).mean(axis=1).reshape(n_blk, 63))

    stick_all = np.concatenate(all_stick_speeds)
    stick_int = np.concatenate(all_stick_int)
    stick_bnd = np.concatenate(all_stick_bnd)
    vel_int = np.concatenate(all_vel_err_int)
    vel_bnd = np.concatenate(all_vel_err_bnd)

    summary = {k: float(np.nanmean([r[k] for r in per_motion])) for k in per_motion[0] if k not in ("motion_id", "frames")}
    summary["n_motions"] = len(per_motion)
    summary["sticking_vel_cm_s"] = {
        "n_obs": int(stick_all.size),
        "mean": float(stick_all.mean()),
        "sd": float(stick_all.std()),
        "q50": float(np.median(stick_all)),
        "q90": float(np.quantile(stick_all, 0.90)),
        "q95": float(np.quantile(stick_all, 0.95)),
        "gt_5_cm_s": float((stick_all > 5.0).mean()),
        "gt_10_cm_s": float((stick_all > 10.0).mean()),
        "gt_20_cm_s": float((stick_all > 20.0).mean()),
    }
    summary["interior_vs_boundary"] = {
        "foot_vel_rmse_interior_m_s": float(np.sqrt(np.mean(vel_int ** 2))),
        "foot_vel_rmse_boundary_m_s": float(np.sqrt(np.mean(vel_bnd ** 2))),
        "sticking_mean_interior_cm_s": float(stick_int.mean()),
        "sticking_mean_boundary_cm_s": float(stick_bnd.mean()),
        "sticking_q90_interior_cm_s": float(np.quantile(stick_int, 0.90)),
        "sticking_q90_boundary_cm_s": float(np.quantile(stick_bnd, 0.90)),
    }

    # Disjoint held-out linear probes (first half of motions fit, second half eval)
    mid_split = len(latents_list) // 2
    X_tr = np.concatenate(latents_list[:mid_split], axis=0)
    X_te = np.concatenate(latents_list[mid_split:], axis=0)
    X_tr_aug = np.concatenate([X_tr, np.ones((len(X_tr), 1))], axis=1)
    X_te_aug = np.concatenate([X_te, np.ones((len(X_te), 1))], axis=1)

    def fit_eval_probe(Y_list):
        Y_tr = np.concatenate(Y_list[:mid_split], axis=0)
        Y_te = np.concatenate(Y_list[mid_split:], axis=0)
        reg = 1.0 * np.eye(X_tr_aug.shape[1])
        reg[-1, -1] = 0.0
        W = np.linalg.solve(X_tr_aug.T @ X_tr_aug + reg, X_tr_aug.T @ Y_tr)
        pred = X_te_aug @ W
        ss_res = np.sum((Y_te - pred) ** 2)
        ss_tot = np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2)
        return {
            "r2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
            "rmse": float(np.sqrt(np.mean((Y_te - pred) ** 2))),
        }

    summary["latent_linear_probes"] = {
        "root_xz_vel_m_s": fit_eval_probe(block_root_vel_list),
        "feet_world_vel_m_s": fit_eval_probe(block_foot_vel_list),
        "nonroot_world_vel_m_s": fit_eval_probe(block_joint_disp_list),
    }
    return summary, per_motion, stick_all


def render_comparison_video(
    motion_id: str,
    raw_np: np.ndarray,
    models: dict,
    native_mean_t: torch.Tensor,
    native_std_t: torch.Tensor,
    bwdr_norm: BWDRNormalizer,
    device: torch.device,
    out_path: Path,
):
    T = (min(raw_np.shape[0], 196) // 4) * 4
    raw_t = torch.from_numpy(raw_np[:T]).unsqueeze(0).to(device)
    with torch.no_grad():
        ref_w = recover_from_ric(raw_t, 22)[0].cpu().numpy()
    panels = [("Recorded", ref_w)]
    for arm_name, label in [("A_native", "Native AE (2k)"), ("B_bwdr", "BWDR AE (2k)")]:
        w, _, _ = decode_arm_to_physical(arm_name, models[arm_name], raw_t, native_mean_t, native_std_t, bwdr_norm)
        panels.append((label, w.cpu().numpy()))

    all_j = np.concatenate([w for _, w in panels], axis=0)
    lo = all_j.min(axis=(0, 1))
    hi = all_j.max(axis=(0, 1))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), dpi=100)
    writer = FFMpegWriter(fps=20)
    with writer.saving(fig, str(out_path), dpi=100):
        for t in range(T):
            for ax, (title, w) in zip(axes, panels):
                ax.clear()
                ax.set_xlim(lo[0] - 0.3, hi[0] + 0.3)
                ax.set_ylim(lo[2] - 0.3, hi[2] + 0.3)
                ax.set_aspect("equal")
                ax.set_title(f"{title} (t={t})")
                pts = w[t]
                for chain in t2m_kinematic_chain:
                    ax.plot(pts[chain, 0], pts[chain, 2], "-o", markersize=3, linewidth=1.8)
                ax.scatter(pts[FEET_IDX, 0], pts[FEET_IDX, 2], c="red", s=22, zorder=5)
                ax.set_xlabel("X (m)")
                ax.set_ylabel("Z (m)")
            fig.suptitle(f"Top-Down Motion Reconstruction: {motion_id}", fontweight="bold")
            fig.tight_layout()
            writer.grab_frame()
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    print("Loading HumanML3D splits...", flush=True)
    train_ids, train_motions = load_split_motions(DATA_ROOT / "train.txt", WINDOW_SIZE)
    val_ids, val_motions = load_split_motions(DATA_ROOT / "val.txt", WINDOW_SIZE)
    print(f"Loaded {len(train_motions)} train motions, {len(val_motions)} val motions.", flush=True)

    native_mean = np.load(DATA_ROOT / "Mean.npy")[:67].astype(np.float32)
    native_std = np.load(DATA_ROOT / "Std.npy")[:67].astype(np.float32)
    native_mean_t = torch.from_numpy(native_mean).to(device)
    native_std_t = torch.from_numpy(native_std).to(device)

    stats = np.load(STATS_PATH)
    bwdr_norm = BWDRNormalizer(stats["phase_mean"], stats["phase_std"], block_size=4, phase_specific=True).to(device)

    rng = np.random.default_rng(SEED)
    train_batches = sample_batch_indices(train_motions, N_UPDATES, BATCH_SIZE, WINDOW_SIZE, rng)
    val_batches = sample_batch_indices(val_motions, 16, BATCH_SIZE, WINDOW_SIZE, rng)

    init_ae = AE_models["AE_Model"](input_width=67)
    init_state = {k: v.cpu().clone() for k, v in init_ae.state_dict().items()}

    ae_a, hist_a, ckpt_a = train_arm(
        "A_native", init_state, train_motions, val_motions, val_batches, train_batches, native_mean_t, native_std_t, bwdr_norm, device
    )
    ae_b, hist_b, ckpt_b = train_arm(
        "B_bwdr", init_state, train_motions, val_motions, val_batches, train_batches, native_mean_t, native_std_t, bwdr_norm, device
    )

    ae_ref = AE_models["AE_Model"](input_width=67).to(device).eval()
    blob = torch.load(PRETRAINED_AE, map_location="cpu", weights_only=False)
    ae_ref.load_state_dict(blob["ae"], strict=True)

    # Evaluate on 128 held-out val motions
    eval_ids = val_ids[:128]
    eval_motions = val_motions[:128]
    models = {"A_native": ae_a, "B_bwdr": ae_b, "Ref_pretrained_native": ae_ref}

    # Also compute recorded movement baseline
    rec_stats = []
    for raw_np in eval_motions:
        T = (min(raw_np.shape[0], 196) // 4) * 4
        raw_t = torch.from_numpy(raw_np[:T]).unsqueeze(0).to(device)
        with torch.no_grad():
            rw = recover_from_ric(raw_t, 22)[0].cpu().numpy()
        rv = np.diff(rw, axis=0) * FPS
        r_foot_y = np.minimum(rw[:-1, FEET_IDX, 1], rw[1:, FEET_IDX, 1])
        r_foot_xz = np.linalg.norm(rv[:, FEET_IDX][:, :, [0, 2]], axis=-1)
        gmask = (r_foot_y < 0.08) & (r_foot_xz < 0.15)
        rec_stats.append({
            "root_travel_m": float((np.linalg.norm(rv[:, 0, [0, 2]], axis=-1) / FPS).sum()),
            "root_speed_m_s": float(np.linalg.norm(rv[:, 0, [0, 2]], axis=-1).mean()),
            "swing_foot_speed_m_s": float(np.linalg.norm(rv[:, FEET_IDX], axis=-1)[~gmask].mean()) if np.any(~gmask) else float("nan"),
            "upper_body_speed_m_s": float(np.linalg.norm(rv[:, UPPER_IDX], axis=-1).mean()),
            "overall_joint_speed_m_s": float(np.linalg.norm(rv[:, 1:], axis=-1).mean()),
        })
    rec_baseline = {k: float(np.nanmean([r[k] for r in rec_stats])) for k in rec_stats[0]}

    eval_summaries = {"Recorded_baseline": rec_baseline}
    stick_arrays = {}
    per_motion_rows = []
    for arm_name, ae_mod in models.items():
        s, pm, stick = evaluate_physical_metrics(
            arm_name, ae_mod, eval_ids, eval_motions, native_mean_t, native_std_t, bwdr_norm, device
        )
        eval_summaries[arm_name] = s
        stick_arrays[arm_name] = stick
        for r in pm:
            per_motion_rows.append({"arm": arm_name, **r})

    # Save per-motion CSV
    with (OUT_DIR / "ae_pilot_per_motion.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_motion_rows[0].keys()))
        w.writeheader()
        w.writerows(per_motion_rows)

    # Save JSON summary & checkpoint manifest
    out_json = {
        "config": {
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "window_size": WINDOW_SIZE,
            "updates": N_UPDATES,
            "warmup_iter": WARMUP_ITER,
            "lr": LR,
            "eval_motions": len(eval_ids),
        },
        "checkpoints": {
            "A_native": {"path": str(ckpt_a), "sha256": sha256(ckpt_a)},
            "B_bwdr": {"path": str(ckpt_b), "sha256": sha256(ckpt_b)},
            "Ref_pretrained_native": {"path": str(PRETRAINED_AE), "sha256": sha256(PRETRAINED_AE)},
        },
        "training_history": {"A_native": hist_a, "B_bwdr": hist_b},
        "evaluation": eval_summaries,
    }
    (OUT_DIR / "ae_pilot_summary.json").write_text(json.dumps(out_json, indent=2) + "\n")

    # Plot learning curves & sticking residual distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ax = axes[0]
    for name, hist, col in [("A_native", hist_a, "#1f77b4"), ("B_bwdr", hist_b, "#2ca02c")]:
        steps = [h["step"] for h in hist]
        vals = [h["val_loss"] for h in hist]
        ax.plot(steps, vals, "-o", label=name, color=col, linewidth=2, markersize=4)
    ax.set_xlabel("Update step")
    ax.set_ylabel("Validation SmoothL1 Loss")
    ax.set_title("Matched-Budget AE Learning Curves")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    bins = np.linspace(0, 30, 45)
    for name, col in [("A_native", "#1f77b4"), ("B_bwdr", "#2ca02c"), ("Ref_pretrained_native", "#7f7f7f")]:
        ax.hist(np.clip(stick_arrays[name], 0, 30), bins=bins, density=True, histtype="step", linewidth=2, label=name, color=col)
    ax.set_xlabel("Sticking Foot Speed (cm/s)")
    ax.set_ylabel("Density")
    ax.set_title("Sticking Support Speed Distribution")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[2]
    arms_p = ["A_native", "B_bwdr", "Ref_pretrained_native"]
    x_pos = np.arange(len(arms_p))
    int_v = [eval_summaries[a]["interior_vs_boundary"]["foot_vel_rmse_interior_m_s"] for a in arms_p]
    bnd_v = [eval_summaries[a]["interior_vs_boundary"]["foot_vel_rmse_boundary_m_s"] for a in arms_p]
    ax.bar(x_pos - 0.18, int_v, width=0.35, label="Interior edges", color="#4c72b0")
    ax.bar(x_pos + 0.18, bnd_v, width=0.35, label="Boundary edges", color="#dd8452")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["Native (2k)", "BWDR (2k)", "Pretrained"])
    ax.set_ylabel("Foot World Vel RMSE (m/s)")
    ax.set_title("Interior vs Block-Boundary Error")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUT_DIR / "ae_pilot_curves_and_residuals.png", dpi=160)
    plt.close(fig)

    # Render 2 representative matched videos
    vdir = OUT_DIR / "videos"
    vdir.mkdir(exist_ok=True)
    for mid in ["001212", "M010213"]:
        p = DATA_ROOT / "new_joint_vecs" / f"{mid}.npy"
        if p.exists():
            render_comparison_video(
                mid, np.load(p)[:, :67].astype(np.float32), models, native_mean_t, native_std_t, bwdr_norm, device,
                vdir / f"{mid}_ae_comparison.mp4"
            )

    print("\n=== AE PILOT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
