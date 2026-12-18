"""Controlled 10,000-update BWDR AE experiment: Baseline (Arm A) vs Position-Velocity (Arm B)."""

import csv
import hashlib
import json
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from utils.bwdr import BWDRNormalizer, bwdr_to_ric, bwdr_to_world_joints, ric_to_bwdr
from utils.bwdr_losses import W_DISPLACEMENT, W_POSITION, compute_bwdr_posvel_loss
from utils.motion_process import recover_from_ric, t2m_kinematic_chain

sys.path.insert(0, str(ROOT / "research" / "bwdr_ae_pilot"))
import physmard_bwdr_boundary_audit as b_audit

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
STATS_PATH = ROOT / "research" / "bwdr_ae_pilot" / "results" / "bwdr_stats.npz"
OUT_DIR = ROOT / "research" / "bwdr_posvel_ae" / "results"
CKPT_OUT = Path("/disk4/jaehoon/bwdr_posvel_ae_20261219")

SEED = 3407
BATCH_SIZE = 256
WINDOW_SIZE = 64
N_UPDATES = 10000
WARMUP_ITER = 2000
LR = 2e-4
SAVE_STEPS = (1000, 2000, 5000, 10000)
LOG_EVERY = 200
GRAD_LOG_EVERY = 500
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
    motions, kept_ids = [], []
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


def grad_norm_of(loss_tensor: torch.Tensor, params: list) -> float:
    grads = torch.autograd.grad(loss_tensor, params, retain_graph=True, allow_unused=True)
    sq = sum((g.detach().square().sum() for g in grads if g is not None), torch.tensor(0.0, device=loss_tensor.device))
    return float(torch.sqrt(sq).item())


def evaluate_checkpoint(
    arm_name: str,
    step: int,
    ae: torch.nn.Module,
    eval_ids: list,
    eval_motions: list,
    bwdr_norm: BWDRNormalizer,
    device: torch.device,
    save_npz_path: Path = None,
):
    ae.eval()
    N = len(eval_ids)
    T_max = 196
    ref_arr = np.zeros((N, T_max, 67), dtype=np.float32)
    pred_arr = np.zeros((N, T_max, 67), dtype=np.float32)
    lengths = np.zeros((N,), dtype=np.int32)

    per_motion = []
    # Pooled accumulators
    sq_pos_sum, n_pos_el = 0.0, 0
    sq_relpos_sum, n_relpos_el = 0.0, 0
    sq_root_xz_sum, sq_root_3d_sum, n_root_frames = 0.0, 0.0, 0
    sq_yaw_sum = 0.0
    sq_root_vel_sum, sq_all_vel_sum, n_vel_edges = 0.0, 0.0, 0
    sq_acc_sum, n_acc_edges = 0.0, 0

    vel_int_list, vel_bnd_list = [], []
    stick_int_list, stick_bnd_list, stick_all_list = [], [], []
    audit_c_list, audit_v_list, audit_m_list = [], [], []

    with torch.no_grad():
        for i, (mid, raw_np) in enumerate(zip(eval_ids, eval_motions)):
            T = (min(raw_np.shape[0], 196) // 4) * 4
            lengths[i] = T
            raw_t = torch.from_numpy(raw_np[:T]).unsqueeze(0).to(device)
            y_ref = ric_to_bwdr(raw_t, block_size=4)
            y_norm = bwdr_norm.normalize(y_ref)
            pred_norm = ae(y_norm)
            y_pred = bwdr_norm.denormalize(pred_norm)

            ref_np = y_ref[0].cpu().numpy()
            pred_np = y_pred[0].cpu().numpy()
            ref_arr[i, :T] = ref_np
            pred_arr[i, :T] = pred_np

            ref_w = recover_from_ric(raw_t, 22)[0].cpu().numpy()
            pred_w = bwdr_to_world_joints(y_pred, block_size=4)[0].cpu().numpy()
            pred_ric = bwdr_to_ric(y_pred, block_size=4)[0]

            ref_yaw = torch.cumsum(torch.cat((raw_t.new_zeros((1,)), raw_t[0, :-1, 0]), dim=0), dim=0).cpu().numpy() * 2.0
            pred_yaw = torch.cumsum(torch.cat((pred_ric.new_zeros((1,)), pred_ric[:-1, 0]), dim=0), dim=0).cpu().numpy() * 2.0
            yaw_diff = np.arctan2(np.sin(pred_yaw - ref_yaw), np.cos(pred_yaw - ref_yaw))

            ref_rel = ref_w[:, 1:] - ref_w[:, :1]
            pred_rel = pred_w[:, 1:] - pred_w[:, :1]

            ref_vel = np.diff(ref_w, axis=0) * FPS
            pred_vel = np.diff(pred_w, axis=0) * FPS
            vel_err = pred_vel - ref_vel

            ref_acc = np.diff(ref_vel, axis=0) * FPS
            pred_acc = np.diff(pred_vel, axis=0) * FPS
            acc_err = pred_acc - ref_acc

            # Pooled sums
            sq_pos_sum += float(np.sum((pred_w - ref_w) ** 2))
            n_pos_el += pred_w.size
            sq_relpos_sum += float(np.sum((pred_rel - ref_rel) ** 2))
            n_relpos_el += pred_rel.size
            sq_root_xz_sum += float(np.sum((pred_w[:, 0, [0, 2]] - ref_w[:, 0, [0, 2]]) ** 2))
            sq_root_3d_sum += float(np.sum((pred_w[:, 0] - ref_w[:, 0]) ** 2))
            sq_yaw_sum += float(np.sum(yaw_diff ** 2))
            n_root_frames += T
            sq_root_vel_sum += float(np.sum(vel_err[:, 0] ** 2))
            sq_all_vel_sum += float(np.sum(vel_err ** 2))
            n_vel_edges += T - 1
            sq_acc_sum += float(np.sum(acc_err ** 2))
            n_acc_edges += T - 2

            # Interior vs boundary feet velocity error
            is_bnd = ((np.arange(T - 1) + 1) % 4) == 0
            is_int = ~is_bnd
            foot_vel_vec_err = np.linalg.norm(vel_err[:, FEET_IDX], axis=-1)
            vel_int_list.append(foot_vel_vec_err[is_int].reshape(-1))
            vel_bnd_list.append(foot_vel_vec_err[is_bnd].reshape(-1))

            # Reference-derived sticking mask
            ref_foot_y = np.minimum(ref_w[:-1, FEET_IDX, 1], ref_w[1:, FEET_IDX, 1])
            ref_foot_spd_xz = np.linalg.norm(ref_vel[:, FEET_IDX][:, :, [0, 2]], axis=-1)
            grounded_mask = (ref_foot_y < 0.08) & (ref_foot_spd_xz < 0.15)
            stick_mask = (ref_foot_y < 0.08) & (ref_foot_spd_xz < 0.05)

            pred_foot_spd_xz_cm = np.linalg.norm(pred_vel[:, FEET_IDX][:, :, [0, 2]], axis=-1) * 100.0
            if np.any(stick_mask):
                stick_all_list.append(pred_foot_spd_xz_cm[stick_mask])
                if np.any(stick_mask & is_int[:, None]):
                    stick_int_list.append(pred_foot_spd_xz_cm[stick_mask & is_int[:, None]])
                if np.any(stick_mask & is_bnd[:, None]):
                    stick_bnd_list.append(pred_foot_spd_xz_cm[stick_mask & is_bnd[:, None]])

            # Exact boundary decomposition from physmard_bwdr_boundary_audit
            c, v_bnd, m_bnd = b_audit.audit(ref_np.astype(np.float64), pred_np.astype(np.float64))
            audit_c_list.append(c)
            audit_v_list.append(v_bnd)
            audit_m_list.append(m_bnd)

            # Motion preservation & penetration diagnostic
            root_spd_pred = np.linalg.norm(pred_vel[:, 0, [0, 2]], axis=-1)
            root_spd_ref = np.linalg.norm(ref_vel[:, 0, [0, 2]], axis=-1)
            swing_mask = ~grounded_mask
            foot_y = pred_w[:, FEET_IDX, 1]

            per_motion.append({
                "arm": arm_name,
                "step": step,
                "motion_id": mid,
                "frames": T,
                "world_pos_rmse_m": float(np.sqrt(np.mean((pred_w - ref_w) ** 2))),
                "root_rel_pos_rmse_m": float(np.sqrt(np.mean((pred_rel - ref_rel) ** 2))),
                "root_xz_err_m": float(np.sqrt(np.mean((pred_w[:, 0, [0, 2]] - ref_w[:, 0, [0, 2]]) ** 2))),
                "root_3d_err_m": float(np.sqrt(np.mean((pred_w[:, 0] - ref_w[:, 0]) ** 2))),
                "root_heading_rmse_rad": float(np.sqrt(np.mean(yaw_diff ** 2))),
                "root_vel_rmse_m_s": float(np.sqrt(np.mean(vel_err[:, 0] ** 2))),
                "all_joint_vel_rmse_m_s": float(np.sqrt(np.mean(vel_err ** 2))),
                "acc_rmse_m_s2": float(np.sqrt(np.mean(acc_err ** 2))),
                "foot_vel_int_rmse_m_s": float(np.sqrt(np.mean(foot_vel_vec_err[is_int] ** 2))),
                "foot_vel_bnd_rmse_m_s": float(np.sqrt(np.mean(foot_vel_vec_err[is_bnd] ** 2))),
                "root_travel_m": float((root_spd_pred / FPS).sum()),
                "ref_root_travel_m": float((root_spd_ref / FPS).sum()),
                "swing_foot_speed_m_s": float(np.linalg.norm(pred_vel[:, FEET_IDX], axis=-1)[swing_mask].mean()) if np.any(swing_mask) else float("nan"),
                "ref_swing_foot_speed_m_s": float(np.linalg.norm(ref_vel[:, FEET_IDX], axis=-1)[swing_mask].mean()) if np.any(swing_mask) else float("nan"),
                "whole_body_speed_m_s": float(np.linalg.norm(pred_vel, axis=-1).mean()),
                "ref_whole_body_speed_m_s": float(np.linalg.norm(ref_vel, axis=-1).mean()),
                "upper_body_speed_m_s": float(np.linalg.norm(pred_vel[:, UPPER_IDX], axis=-1).mean()),
                "ref_upper_body_speed_m_s": float(np.linalg.norm(ref_vel[:, UPPER_IDX], axis=-1).mean()),
                "upper_body_pos_rmse_m": float(np.sqrt(np.mean((pred_w[:, UPPER_IDX] - ref_w[:, UPPER_IDX]) ** 2))),
                "foot_pen_mean_m": float(np.maximum(0.0, -foot_y).mean()),
                "foot_pen_frac": float((foot_y < 0.0).mean()),
            })

    if save_npz_path is not None:
        np.savez_compressed(
            save_npz_path,
            reference=ref_arr,
            prediction=pred_arr,
            lengths=lengths,
            motion_ids=np.asarray(eval_ids),
        )

    vel_int = np.concatenate(vel_int_list)
    vel_bnd = np.concatenate(vel_bnd_list)
    foot_int_rmse = float(np.sqrt(np.mean(vel_int ** 2)))
    foot_bnd_rmse = float(np.sqrt(np.mean(vel_bnd ** 2)))
    stick_all = np.concatenate(stick_all_list)
    stick_int = np.concatenate(stick_int_list)
    stick_bnd = np.concatenate(stick_bnd_list)

    audit_summary = b_audit.summarize(
        np.concatenate(audit_c_list, axis=1),
        np.concatenate(audit_v_list),
        np.concatenate(audit_m_list),
    )

    pm_keys = [
        "world_pos_rmse_m", "root_rel_pos_rmse_m", "root_xz_err_m", "root_3d_err_m",
        "root_heading_rmse_rad", "root_vel_rmse_m_s", "all_joint_vel_rmse_m_s",
        "acc_rmse_m_s2", "foot_vel_int_rmse_m_s", "foot_vel_bnd_rmse_m_s",
        "root_travel_m", "ref_root_travel_m", "swing_foot_speed_m_s", "ref_swing_foot_speed_m_s",
        "whole_body_speed_m_s", "ref_whole_body_speed_m_s", "upper_body_speed_m_s",
        "ref_upper_body_speed_m_s", "upper_body_pos_rmse_m", "foot_pen_mean_m", "foot_pen_frac",
    ]
    per_motion_mean = {k: float(np.nanmean([r[k] for r in per_motion])) for k in pm_keys}
    per_motion_sd = {k: float(np.nanstd([r[k] for r in per_motion])) for k in pm_keys}

    pooled = {
        "world_pos_rmse_m": float(np.sqrt(sq_pos_sum / n_pos_el)),
        "root_rel_pos_rmse_m": float(np.sqrt(sq_relpos_sum / n_relpos_el)),
        "root_xz_err_m": float(np.sqrt(sq_root_xz_sum / (n_root_frames * 2))),
        "root_3d_err_m": float(np.sqrt(sq_root_3d_sum / (n_root_frames * 3))),
        "root_heading_rmse_rad": float(np.sqrt(sq_yaw_sum / n_root_frames)),
        "root_vel_rmse_m_s": float(np.sqrt(sq_root_vel_sum / (n_vel_edges * 3))),
        "all_joint_vel_rmse_m_s": float(np.sqrt(sq_all_vel_sum / (n_vel_edges * 22 * 3))),
        "acc_rmse_m_s2": float(np.sqrt(sq_acc_sum / (n_acc_edges * 22 * 3))),
        "foot_vel_int_rmse_m_s": foot_int_rmse,
        "foot_vel_bnd_rmse_m_s": foot_bnd_rmse,
        "boundary_to_interior_ratio": float(foot_bnd_rmse / max(foot_int_rmse, 1e-8)),
        "sticking_all_mean_cm_s": float(stick_all.mean()),
        "sticking_int_mean_cm_s": float(stick_int.mean()),
        "sticking_int_q90_cm_s": float(np.quantile(stick_int, 0.90)),
        "sticking_bnd_mean_cm_s": float(stick_bnd.mean()),
        "sticking_bnd_q90_cm_s": float(np.quantile(stick_bnd, 0.90)),
    }

    return {
        "arm": arm_name,
        "step": step,
        "pooled": pooled,
        "per_motion_mean": per_motion_mean,
        "per_motion_sd": per_motion_sd,
        "boundary_audit": audit_summary,
    }, per_motion


def train_and_eval_arm(
    arm_name: str,
    use_posvel: bool,
    init_state: dict,
    train_motions: list,
    val_motions: list,
    train_batches: list,
    val_batches: list,
    eval_ids: list,
    eval_motions: list,
    bwdr_norm: BWDRNormalizer,
    device: torch.device,
    results_accum: dict,
):
    print(f"\n=== Training {arm_name} (use_posvel={use_posvel}, updates={N_UPDATES}) ===", flush=True)
    ae = AE_models["AE_Model"](input_width=67).to(device)
    ae.load_state_dict({k: v.clone() for k, v in init_state.items()})
    params = [p for p in ae.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(ae.parameters(), lr=LR, betas=(0.9, 0.99), weight_decay=0.0)

    def make_batch(src, m_ids, starts):
        raw = np.stack([src[m][s : s + WINDOW_SIZE] for m, s in zip(m_ids, starts)], axis=0)
        return bwdr_norm.normalize(ric_to_bwdr(torch.from_numpy(raw).to(device), block_size=4))

    def eval_val_loss():
        ae.eval()
        agg = {"native_rec": [], "native_exp": [], "native": [], "position": [], "displacement": [], "total": []}
        with torch.no_grad():
            for m_ids, starts in val_batches:
                x = make_batch(val_motions, m_ids, starts)
                pred = ae(x)
                _, comp = compute_bwdr_posvel_loss(pred, x, bwdr_norm, use_posvel=use_posvel)
                for k in agg:
                    agg[k].append(float(comp[k].item()))
        return {k: float(np.mean(v)) for k, v in agg.items()}

    history = []
    grad_logs = []
    ckpt_evals = {}
    ckpt_hashes = {}
    t0 = time.time()

    CKPT_OUT.mkdir(parents=True, exist_ok=True)

    for step in range(1, N_UPDATES + 1):
        ae.train()
        cur_lr = LR * min(1.0, float(step) / float(WARMUP_ITER))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        m_ids, starts = train_batches[step - 1]
        x = make_batch(train_motions, m_ids, starts)
        pred = ae(x)
        loss, comp = compute_bwdr_posvel_loss(pred, x, bwdr_norm, use_posvel=use_posvel)

        if step % GRAD_LOG_EVERY == 0 or step == 1:
            g_nat = grad_norm_of(comp["native"], params)
            g_pos = grad_norm_of(W_POSITION * comp["position"], params) if use_posvel else 0.0
            g_disp = grad_norm_of(W_DISPLACEMENT * comp["displacement"], params) if use_posvel else 0.0
            grad_logs.append({
                "step": step,
                "grad_norm_native": g_nat,
                "grad_norm_weighted_position": g_pos,
                "grad_norm_weighted_displacement": g_disp,
            })

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % LOG_EVERY == 0 or step == N_UPDATES:
            val_c = eval_val_loss()
            history.append({
                "step": step,
                "lr": cur_lr,
                "train": {k: float(v.item()) for k, v in comp.items()},
                "val": val_c,
            })
            print(
                f"  step={step:5d}: tr_tot={comp['total'].item():.4f} val_tot={val_c['total']:.4f} "
                f"(nat={val_c['native']:.4f}, pos={val_c['position']:.4f}, disp={val_c['displacement']:.4f}) "
                f"[{time.time()-t0:.1f}s]",
                flush=True,
            )

        if step in SAVE_STEPS:
            ckpt_p = CKPT_OUT / f"{arm_name}_step{step}.pt"
            torch.save({"ae": ae.state_dict(), "step": step, "arm": arm_name}, ckpt_p)
            ckpt_hashes[str(step)] = {"path": str(ckpt_p), "sha256": sha256(ckpt_p)}
            npz_p = OUT_DIR / f"{arm_name}_step{step}_predictions.npz" if step == N_UPDATES else None
            ev, pm = evaluate_checkpoint(arm_name, step, ae, eval_ids, eval_motions, bwdr_norm, device, save_npz_path=npz_p)
            ckpt_evals[str(step)] = ev
            print(
                f"    -> EVAL step={step}: bnd_vel={ev['pooled']['foot_vel_bnd_rmse_m_s']:.4f} "
                f"int_vel={ev['pooled']['foot_vel_int_rmse_m_s']:.4f} "
                f"ratio={ev['pooled']['boundary_to_interior_ratio']:.2f} "
                f"stick_bnd={ev['pooled']['sticking_bnd_mean_cm_s']:.2f} cm/s",
                flush=True,
            )
            if step == N_UPDATES:
                with (OUT_DIR / f"{arm_name}_per_motion_step{step}.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(pm[0].keys()))
                    w.writeheader()
                    w.writerows(pm)

    results_accum["arms"][arm_name] = {
        "use_posvel": use_posvel,
        "checkpoints": ckpt_hashes,
        "history": history,
        "grad_logs": grad_logs,
        "evaluations": ckpt_evals,
    }
    (OUT_DIR / "posvel_ae_summary.json").write_text(json.dumps(results_accum, indent=2) + "\n")
    return ae


def render_comparison_video(
    motion_id: str,
    raw_np: np.ndarray,
    ae_a: torch.nn.Module,
    ae_b: torch.nn.Module,
    bwdr_norm: BWDRNormalizer,
    device: torch.device,
    out_path: Path,
):
    T = (min(raw_np.shape[0], 196) // 4) * 4
    raw_t = torch.from_numpy(raw_np[:T]).unsqueeze(0).to(device)
    with torch.no_grad():
        ref_w = recover_from_ric(raw_t, 22)[0].cpu().numpy()
        y_norm = bwdr_norm.normalize(ric_to_bwdr(raw_t, block_size=4))
        w_a = bwdr_to_world_joints(bwdr_norm.denormalize(ae_a(y_norm)), block_size=4)[0].cpu().numpy()
        w_b = bwdr_to_world_joints(bwdr_norm.denormalize(ae_b(y_norm)), block_size=4)[0].cpu().numpy()

    panels = [("Recorded Reference", ref_w), ("Arm A: Baseline BWDR (10k)", w_a), ("Arm B: Pos-Vel BWDR (10k)", w_b)]
    foot_speeds = {
        name: np.linalg.norm(np.diff(w[:, FEET_IDX][:, :, [0, 2]], axis=0), axis=-1).mean(axis=1) * FPS * 100.0
        for name, w in panels
    }
    all_j = np.concatenate([w for _, w in panels], axis=0)
    lo, hi = all_j.min(axis=(0, 1)), all_j.max(axis=(0, 1))

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), gridspec_kw={"height_ratios": [2.2, 1.0]}, dpi=100)
    writer = FFMpegWriter(fps=20)
    t_edges = np.arange(T - 1)
    bnd_x = np.arange(3, T - 1, 4)

    with writer.saving(fig, str(out_path), dpi=100):
        for t in range(T):
            for col, (title, w) in enumerate(panels):
                ax = axes[0, col]
                ax.clear()
                ax.set_xlim(lo[0] - 0.3, hi[0] + 0.3)
                ax.set_ylim(lo[2] - 0.3, hi[2] + 0.3)
                ax.set_aspect("equal")
                ax.set_title(f"{title} (t={t})")
                pts = w[t]
                for chain in t2m_kinematic_chain:
                    ax.plot(pts[chain, 0], pts[chain, 2], "-o", markersize=2.5, linewidth=1.6)
                ax.scatter(pts[FEET_IDX, 0], pts[FEET_IDX, 2], c="red", s=20, zorder=5)
                ax.set_xlabel("X (m)")
                ax.set_ylabel("Z (m)")

                ax2 = axes[1, col]
                ax2.clear()
                ax2.plot(t_edges, foot_speeds[title], color="#1f77b4", linewidth=1.3)
                for bx in bnd_x:
                    ax2.axvline(bx, color="orange", alpha=0.35, linewidth=0.8)
                ax2.axvline(min(t, T - 2), color="red", linewidth=1.5)
                ax2.set_ylim(0, max(80.0, float(max(foot_speeds[title].max(), 10.0)) * 1.1))
                ax2.set_xlabel("Edge t -> t+1 (orange = block boundary)")
                ax2.set_ylabel("Mean Foot XZ Speed (cm/s)")
            fig.suptitle(f"BWDR AE Reconstruction Comparison: {motion_id}", fontweight="bold")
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

    train_ids, train_motions = load_split_motions(DATA_ROOT / "train.txt", WINDOW_SIZE)
    val_ids, val_motions = load_split_motions(DATA_ROOT / "val.txt", WINDOW_SIZE)
    eval_ids, eval_motions = val_ids[:128], val_motions[:128]

    stats = np.load(STATS_PATH)
    bwdr_norm = BWDRNormalizer(stats["phase_mean"], stats["phase_std"], block_size=4, phase_specific=True).to(device)

    rng = np.random.default_rng(SEED)
    train_batches = sample_batch_indices(train_motions, N_UPDATES, BATCH_SIZE, WINDOW_SIZE, rng)
    val_batches = sample_batch_indices(val_motions, 16, BATCH_SIZE, WINDOW_SIZE, rng)

    init_ae = AE_models["AE_Model"](input_width=67)
    init_state = {k: v.cpu().clone() for k, v in init_ae.state_dict().items()}

    results_accum = {
        "config": {
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "window_size": WINDOW_SIZE,
            "updates": N_UPDATES,
            "warmup_iter": WARMUP_ITER,
            "lr": LR,
            "save_steps": list(SAVE_STEPS),
            "eval_motions": len(eval_ids),
            "w_position": W_POSITION,
            "w_displacement": W_DISPLACEMENT,
        },
        "arms": {},
    }

    ae_a = train_and_eval_arm(
        "A_baseline_bwdr", False, init_state, train_motions, val_motions,
        train_batches, val_batches, eval_ids, eval_motions, bwdr_norm, device, results_accum
    )
    ae_b = train_and_eval_arm(
        "B_posvel_bwdr", True, init_state, train_motions, val_motions,
        train_batches, val_batches, eval_ids, eval_motions, bwdr_norm, device, results_accum
    )

    # Save checkpoint summary CSV
    csv_rows = []
    for arm_name, ad in results_accum["arms"].items():
        for step_s, ev in ad["evaluations"].items():
            csv_rows.append({
                "arm": arm_name,
                "step": int(step_s),
                **ev["pooled"],
                "anchor_energy": ev["boundary_audit"]["energy_matrix_m2_s2"][0][0],
                "disp_energy": ev["boundary_audit"]["energy_matrix_m2_s2"][1][1],
                "root_energy": ev["boundary_audit"]["energy_matrix_m2_s2"][2][2],
                "total_bnd_energy": ev["boundary_audit"]["energy_total"],
            })
    with (OUT_DIR / "posvel_ae_checkpoints.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Plot curves & boundary progression
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ax = axes[0]
    for arm_name, col, lbl in [("A_baseline_bwdr", "#1f77b4", "Arm A: Baseline BWDR"), ("B_posvel_bwdr", "#2ca02c", "Arm B: Pos-Vel BWDR")]:
        h = results_accum["arms"][arm_name]["history"]
        ax.plot([x["step"] for x in h], [x["val"]["native"] for x in h], label=lbl, color=col, linewidth=2)
    ax.set_xlabel("Update step")
    ax.set_ylabel("Validation L_native")
    ax.set_title("Validation L_native Learning Curve")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    for arm_name, col, lbl in [("A_baseline_bwdr", "#1f77b4", "Arm A"), ("B_posvel_bwdr", "#2ca02c", "Arm B")]:
        evs = results_accum["arms"][arm_name]["evaluations"]
        steps_s = sorted(evs.keys(), key=int)
        steps_i = [int(s) for s in steps_s]
        ax.plot(steps_i, [evs[s]["pooled"]["foot_vel_bnd_rmse_m_s"] for s in steps_s], "-o", color=col, label=f"{lbl} Boundary", linewidth=2)
        ax.plot(steps_i, [evs[s]["pooled"]["foot_vel_int_rmse_m_s"] for s in steps_s], "--s", color=col, label=f"{lbl} Interior", linewidth=1.8)
    ax.set_xlabel("Update step")
    ax.set_ylabel("Foot World Vel RMSE (m/s)")
    ax.set_title("Interior vs Block-Boundary Foot Vel RMSE")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    for arm_name, col, lbl in [("A_baseline_bwdr", "#1f77b4", "Arm A"), ("B_posvel_bwdr", "#2ca02c", "Arm B")]:
        evs = results_accum["arms"][arm_name]["evaluations"]
        steps_s = sorted(evs.keys(), key=int)
        steps_i = [int(s) for s in steps_s]
        ax.plot(steps_i, [evs[s]["pooled"]["sticking_bnd_mean_cm_s"] for s in steps_s], "-o", color=col, label=f"{lbl} Boundary", linewidth=2)
        ax.plot(steps_i, [evs[s]["pooled"]["sticking_int_mean_cm_s"] for s in steps_s], "--s", color=col, label=f"{lbl} Interior", linewidth=1.8)
    ax.set_xlabel("Update step")
    ax.set_ylabel("Sticking Speed (cm/s)")
    ax.set_title("Sticking Support Speed: Boundary vs Interior")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "posvel_ae_curves_and_boundary.png", dpi=160)
    plt.close(fig)

    # Render 5 matched comparison videos (including 001212, M010213, and 3 val motions)
    vdir = OUT_DIR / "videos"
    vdir.mkdir(exist_ok=True)
    vid_targets = [("001212", DATA_ROOT / "new_joint_vecs" / "001212.npy"),
                   ("M010213", DATA_ROOT / "new_joint_vecs" / "M010213.npy")]
    for mid, raw_np in zip(eval_ids[:3], eval_motions[:3]):
        vid_targets.append((mid, raw_np))
    for item in vid_targets:
        mid = item[0]
        raw_np = np.load(item[1])[:, :67].astype(np.float32) if isinstance(item[1], Path) else item[1]
        render_comparison_video(mid, raw_np, ae_a, ae_b, bwdr_norm, device, vdir / f"{mid}_posvel_comparison.mp4")

    print("\n=== POS-VEL AE EXPERIMENT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
