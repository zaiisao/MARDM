"""Train single CAWD (lambda=0.10) AE with original L_native objective and evaluate vs historical arms."""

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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from utils.cawd import CAWDNormalizer, DEFAULT_LAMBDA, cawd_to_ric, cawd_to_world_joints, ric_to_cawd
from utils.motion_process import recover_from_ric, t2m_kinematic_chain

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
STATS_PATH = ROOT / "research" / "cawd_ae" / "results" / "cawd_stats.npz"
HIST_CSV = ROOT / "research" / "bwdr_phase_separated_ae" / "results" / "five_arm_checkpoints.csv"
HIST_PM_CSV = ROOT / "research" / "bwdr_phase_separated_ae" / "results" / "five_arm_per_motion_step10000.csv"
CKPT_OUT = Path("/disk4/jaehoon/cawd_ae_20261219")
OUT_DIR = ROOT / "research" / "cawd_ae" / "results"

SEED = 3407
BATCH_SIZE = 256
WINDOW_SIZE = 64
N_UPDATES = 10000
WARMUP_ITER = 2000
LR = 2e-4
SAVE_STEPS = (1000, 2000, 5000, 10000)
LOG_EVERY = 200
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


def evaluate_cawd(step, ae, eval_ids, eval_motions, cawd_norm, device, save_npz=None):
    ae.eval()
    N, T_max = len(eval_ids), 196
    ref_arr = np.zeros((N, T_max, 67), dtype=np.float32)
    pred_arr = np.zeros((N, T_max, 67), dtype=np.float32)
    lengths = np.zeros((N,), dtype=np.int32)

    sq_pos, n_pos = 0.0, 0
    sq_rel, n_rel = 0.0, 0
    sq_rxz, sq_r3d, sq_yaw, n_root = 0.0, 0.0, 0.0, 0
    sq_rvel, sq_avel, n_vel = 0.0, 0.0, 0
    sq_acc, n_acc = 0.0, 0
    phase_vel_l = {0: [], 1: [], 2: [], 3: []}
    stick_all_l = []
    stick_phase_l = {0: [], 1: [], 2: [], 3: []}
    per_motion = []

    with torch.no_grad():
        for i, (mid, raw_np) in enumerate(zip(eval_ids, eval_motions)):
            T = (min(raw_np.shape[0], 196) // 4) * 4
            lengths[i] = T
            raw_t = torch.from_numpy(raw_np[:T]).unsqueeze(0).to(device)
            y_ref = ric_to_cawd(raw_t, lam=DEFAULT_LAMBDA)
            y_pred = cawd_norm.denormalize(ae(cawd_norm.normalize(y_ref)))
            ref_arr[i, :T] = y_ref[0].cpu().numpy()
            pred_arr[i, :T] = y_pred[0].cpu().numpy()

            ref_w = recover_from_ric(raw_t, 22)[0].cpu().numpy()
            pred_w = cawd_to_world_joints(y_pred, lam=DEFAULT_LAMBDA)[0].cpu().numpy()
            pred_ric = cawd_to_ric(y_pred, lam=DEFAULT_LAMBDA)[0]

            ref_yaw = torch.cumsum(torch.cat((raw_t.new_zeros((1,)), raw_t[0, :-1, 0]), dim=0), dim=0).cpu().numpy() * 2.0
            pred_yaw = torch.cumsum(torch.cat((pred_ric.new_zeros((1,)), pred_ric[:-1, 0]), dim=0), dim=0).cpu().numpy() * 2.0
            yaw_diff = np.arctan2(np.sin(pred_yaw - ref_yaw), np.cos(pred_yaw - ref_yaw))

            ref_rel, pred_rel = ref_w[:, 1:] - ref_w[:, :1], pred_w[:, 1:] - pred_w[:, :1]
            ref_vel, pred_vel = np.diff(ref_w, axis=0) * FPS, np.diff(pred_w, axis=0) * FPS
            vel_err = pred_vel - ref_vel
            ref_acc, pred_acc = np.diff(ref_vel, axis=0) * FPS, np.diff(pred_vel, axis=0) * FPS
            acc_err = pred_acc - ref_acc
            ref_jerk, pred_jerk = np.diff(ref_w, n=3, axis=0), np.diff(pred_w, n=3, axis=0)

            sq_pos += float(np.sum((pred_w - ref_w) ** 2)); n_pos += pred_w.size
            sq_rel += float(np.sum((pred_rel - ref_rel) ** 2)); n_rel += ref_rel.size
            sq_rxz += float(np.sum((pred_w[:, 0, [0, 2]] - ref_w[:, 0, [0, 2]]) ** 2))
            sq_r3d += float(np.sum((pred_w[:, 0] - ref_w[:, 0]) ** 2))
            sq_yaw += float(np.sum(yaw_diff ** 2)); n_root += T
            sq_rvel += float(np.sum(vel_err[:, 0] ** 2))
            sq_avel += float(np.sum(vel_err ** 2)); n_vel += T - 1
            sq_acc += float(np.sum(acc_err ** 2)); n_acc += T - 2

            edge_phase = np.arange(T - 1) % 4
            f_err = np.linalg.norm(vel_err[:, FEET_IDX], axis=-1)
            ref_fy = np.minimum(ref_w[:-1, FEET_IDX, 1], ref_w[1:, FEET_IDX, 1])
            ref_fxz = np.linalg.norm(ref_vel[:, FEET_IDX][:, :, [0, 2]], axis=-1)
            gmask = (ref_fy < 0.08) & (ref_fxz < 0.15)
            smask = (ref_fy < 0.08) & (ref_fxz < 0.05)
            pf_cm = np.linalg.norm(pred_vel[:, FEET_IDX][:, :, [0, 2]], axis=-1) * 100.0
            if np.any(smask):
                stick_all_l.append(pf_cm[smask])
            for ph in range(4):
                pm = edge_phase == ph
                phase_vel_l[ph].append(f_err[pm].reshape(-1))
                if np.any(smask & pm[:, None]):
                    stick_phase_l[ph].append(pf_cm[smask & pm[:, None]])

            r_spd = np.linalg.norm(pred_vel[:, 0, [0, 2]], axis=-1)
            is_bnd = edge_phase == 3
            is_int = ~is_bnd
            per_motion.append({
                "arm": "F_cawd", "step": step, "motion_id": mid, "frames": T,
                "world_pos_rmse_m": float(np.sqrt(np.mean((pred_w - ref_w) ** 2))),
                "root_rel_pos_rmse_m": float(np.sqrt(np.mean((pred_rel - ref_rel) ** 2))),
                "root_xz_err_m": float(np.sqrt(np.mean((pred_w[:, 0, [0, 2]] - ref_w[:, 0, [0, 2]]) ** 2))),
                "root_heading_rmse_rad": float(np.sqrt(np.mean(yaw_diff ** 2))),
                "root_vel_rmse_m_s": float(np.sqrt(np.mean(vel_err[:, 0] ** 2))),
                "all_joint_vel_rmse_m_s": float(np.sqrt(np.mean(vel_err ** 2))),
                "acc_rmse_m_s2": float(np.sqrt(np.mean(acc_err ** 2))),
                "foot_vel_int_rmse_m_s": float(np.sqrt(np.mean(f_err[is_int] ** 2))),
                "foot_vel_bnd_rmse_m_s": float(np.sqrt(np.mean(f_err[is_bnd] ** 2))),
                "foot_jerk_ratio": float(np.linalg.norm(pred_jerk[:, FEET_IDX]) / max(np.linalg.norm(ref_jerk[:, FEET_IDX]), 1e-8)),
                "root_travel_m": float((r_spd / FPS).sum()),
                "swing_foot_speed_m_s": float(np.linalg.norm(pred_vel[:, FEET_IDX], axis=-1)[~gmask].mean()) if np.any(~gmask) else float("nan"),
                "whole_body_speed_m_s": float(np.linalg.norm(pred_vel, axis=-1).mean()),
                "foot_pen_mean_m": float(np.maximum(0.0, -pred_w[:, FEET_IDX, 1]).mean()),
            })

    if save_npz is not None:
        np.savez_compressed(save_npz, reference=ref_arr, prediction=pred_arr, lengths=lengths, motion_ids=np.asarray(eval_ids))

    phase_rmse = {str(ph): float(np.sqrt(np.mean(np.concatenate(phase_vel_l[ph]) ** 2))) for ph in range(4)}
    fi_r = float(np.sqrt(np.mean(np.concatenate([np.concatenate(phase_vel_l[p]) for p in (0, 1, 2)]) ** 2)))
    fb_r = phase_rmse["3"]
    sa = np.concatenate(stick_all_l)
    stick_phase_mean = {str(ph): float(np.concatenate(stick_phase_l[ph]).mean()) for ph in range(4)}

    pooled = {
        "world_pos_rmse_m": float(np.sqrt(sq_pos / n_pos)),
        "root_rel_pos_rmse_m": float(np.sqrt(sq_rel / n_rel)),
        "root_xz_err_m": float(np.sqrt(sq_rxz / (n_root * 2))),
        "root_3d_err_m": float(np.sqrt(sq_r3d / (n_root * 3))),
        "root_heading_rmse_rad": float(np.sqrt(sq_yaw / n_root)),
        "root_vel_rmse_m_s": float(np.sqrt(sq_rvel / (n_vel * 3))),
        "all_joint_vel_rmse_m_s": float(np.sqrt(sq_avel / (n_vel * 22 * 3))),
        "acc_rmse_m_s2": float(np.sqrt(sq_acc / (n_acc * 22 * 3))),
        "foot_vel_int_rmse_m_s": fi_r,
        "foot_vel_bnd_rmse_m_s": fb_r,
        "bnd_int_ratio": float(fb_r / max(fi_r, 1e-8)),
        "foot_vel_by_phase_m_s": phase_rmse,
        "sticking_all": {"mean": float(sa.mean()), "sd": float(sa.std()), "q50": float(np.median(sa)), "q90": float(np.quantile(sa, 0.90)), "q95": float(np.quantile(sa, 0.95))},
        "sticking_by_phase_mean_cm_s": stick_phase_mean,
    }
    pm_mean = {k: float(np.nanmean([r[k] for r in per_motion])) for k in per_motion[0] if k not in ("arm", "step", "motion_id", "frames")}
    return {"pooled": pooled, "per_motion_mean": pm_mean}, per_motion


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    _, train_motions = load_split_motions(DATA_ROOT / "train.txt", WINDOW_SIZE)
    val_ids, val_motions = load_split_motions(DATA_ROOT / "val.txt", WINDOW_SIZE)
    eval_ids, eval_motions = val_ids[:128], val_motions[:128]

    stats = np.load(STATS_PATH)
    cawd_norm = CAWDNormalizer(stats["mean"], stats["std"]).to(device)

    rng = np.random.default_rng(SEED)
    train_batches = sample_batch_indices(train_motions, N_UPDATES, BATCH_SIZE, WINDOW_SIZE, rng)
    val_batches = sample_batch_indices(val_motions, 16, BATCH_SIZE, WINDOW_SIZE, rng)

    ae = AE_models["AE_Model"](input_width=67).to(device)
    optimizer = torch.optim.AdamW(ae.parameters(), lr=LR, betas=(0.9, 0.99), weight_decay=0.0)

    def make_batch(src, m_ids, starts):
        raw = np.stack([src[m][s : s + WINDOW_SIZE] for m, s in zip(m_ids, starts)], axis=0)
        return cawd_norm.normalize(ric_to_cawd(torch.from_numpy(raw).to(device), lam=DEFAULT_LAMBDA))

    history, ckpt_hashes, evals = [], {}, {}
    t0 = time.time()
    print(f"\n=== Training F_cawd (lambda={DEFAULT_LAMBDA}, L_native only, {N_UPDATES} updates) ===", flush=True)

    for step in range(1, N_UPDATES + 1):
        ae.train()
        cur_lr = LR * min(1.0, float(step) / float(WARMUP_ITER))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        m_ids, starts = train_batches[step - 1]
        x = make_batch(train_motions, m_ids, starts)
        pred = ae(x)
        loss = F.smooth_l1_loss(pred, x) + F.smooth_l1_loss(pred[..., 4:67], x[..., 4:67])
        optimizer.zero_grad(); loss.backward(); optimizer.step()

        if step % LOG_EVERY == 0 or step == N_UPDATES:
            ae.eval()
            vls = []
            with torch.no_grad():
                for vm, vs in val_batches:
                    vx = make_batch(val_motions, vm, vs)
                    vp = ae(vx)
                    vls.append(float((F.smooth_l1_loss(vp, vx) + F.smooth_l1_loss(vp[..., 4:67], vx[..., 4:67])).item()))
            history.append({"step": step, "lr": cur_lr, "train_loss": float(loss.item()), "val_loss": float(np.mean(vls))})
            print(f"  [F_cawd] step={step:5d}: tr={loss.item():.5f} val={np.mean(vls):.5f} [{time.time()-t0:.1f}s]", flush=True)

        if step in SAVE_STEPS:
            ckpt_p = CKPT_OUT / f"F_cawd_step{step}.pt"
            torch.save({"ae": ae.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "arm": "F_cawd"}, ckpt_p)
            ckpt_hashes[str(step)] = {"path": str(ckpt_p), "sha256": sha256(ckpt_p)}
            npz_p = OUT_DIR / "F_cawd_step10000_predictions.npz" if step == N_UPDATES else None
            ev, pm = evaluate_cawd(step, ae, eval_ids, eval_motions, cawd_norm, device, save_npz=npz_p)
            evals[str(step)] = ev
            p = ev["pooled"]
            print(f"    -> EVAL step={step}: int={p['foot_vel_int_rmse_m_s']:.4f} bnd={p['foot_vel_bnd_rmse_m_s']:.4f} ratio={p['bnd_int_ratio']:.2f} stick={p['sticking_all']['mean']:.2f} cm/s phases={p['foot_vel_by_phase_m_s']}", flush=True)
            if step == N_UPDATES:
                with (OUT_DIR / "cawd_ae_per_motion_step10000.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(pm[0].keys())); w.writeheader(); w.writerows(pm)
                pm_cawd = pm

    # Paired comparisons vs historical D_phase_sep_nopos and E_native at step 10k
    hist_by_arm = {}
    if HIST_PM_CSV.exists():
        with HIST_PM_CSV.open() as f:
            for row in csv.DictReader(f):
                hist_by_arm.setdefault(row["arm"], []).append(row)
    paired = {}
    for base in ("D_phase_sep_nopos", "E_native"):
        if base in hist_by_arm:
            paired[f"F_cawd_vs_{base}"] = {}
            for m in ("foot_vel_int_rmse_m_s", "foot_vel_bnd_rmse_m_s", "world_pos_rmse_m", "root_xz_err_m", "all_joint_vel_rmse_m_s"):
                vf = np.array([r[m] for r in pm_cawd], dtype=np.float64)
                vb = np.array([float(r[m]) for r in hist_by_arm[base]], dtype=np.float64)
                diff = vf - vb
                paired[f"F_cawd_vs_{base}"][m] = {"mean_diff": float(diff.mean()), "n_improved": int((diff < 0).sum()), "n_worsened": int((diff > 0).sum())}

    # Save CSV & JSON
    rows_c = []
    for s_str, ev in evals.items():
        p = ev["pooled"]
        rows_c.append({
            "arm": "F_cawd", "step": int(s_str),
            "world_pos_rmse_m": p["world_pos_rmse_m"], "root_rel_pos_rmse_m": p["root_rel_pos_rmse_m"],
            "root_xz_err_m": p["root_xz_err_m"], "root_vel_rmse_m_s": p["root_vel_rmse_m_s"],
            "root_heading_rmse_rad": p["root_heading_rmse_rad"], "all_joint_vel_rmse_m_s": p["all_joint_vel_rmse_m_s"],
            "acc_rmse_m_s2": p["acc_rmse_m_s2"], "foot_vel_int_rmse_m_s": p["foot_vel_int_rmse_m_s"],
            "foot_vel_bnd_rmse_m_s": p["foot_vel_bnd_rmse_m_s"], "bnd_int_ratio": p["bnd_int_ratio"],
            "stick_all_mean": p["sticking_all"]["mean"], "stick_all_q90": p["sticking_all"]["q90"], "stick_all_q95": p["sticking_all"]["q95"],
            "phase0_vel": p["foot_vel_by_phase_m_s"]["0"], "phase1_vel": p["foot_vel_by_phase_m_s"]["1"],
            "phase2_vel": p["foot_vel_by_phase_m_s"]["2"], "phase3_vel": p["foot_vel_by_phase_m_s"]["3"],
            "foot_jerk_ratio": ev["per_motion_mean"]["foot_jerk_ratio"],
            "root_travel_m": ev["per_motion_mean"]["root_travel_m"],
            "swing_foot_speed_m_s": ev["per_motion_mean"]["swing_foot_speed_m_s"],
            "whole_body_speed_m_s": ev["per_motion_mean"]["whole_body_speed_m_s"],
        })
    with (OUT_DIR / "cawd_ae_checkpoints.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_c[0].keys())); w.writeheader(); w.writerows(rows_c)

    (OUT_DIR / "cawd_ae_train_log.json").write_text(json.dumps({"lambda": DEFAULT_LAMBDA, "checkpoints": ckpt_hashes, "history": history}, indent=2) + "\n")
    (OUT_DIR / "cawd_ae_evaluation.json").write_text(json.dumps({"evaluations": evals, "paired_10k": paired}, indent=2) + "\n")

    # Plot 4-phase RMSE & training curve
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].plot([h["step"] for h in history], [h["val_loss"] for h in history], color="#d62728", linewidth=2, label="F_cawd val L_native")
    axes[0].set_xlabel("Update step"); axes[0].set_ylabel("Validation L_native"); axes[0].set_title("CAWD (λ=0.10) Training Curve"); axes[0].grid(True, alpha=0.3); axes[0].legend()

    ph_vals = [evals["10000"]["pooled"]["foot_vel_by_phase_m_s"][str(p)] for p in range(4)]
    axes[1].bar(np.arange(4), ph_vals, color=["#4c72b0", "#4c72b0", "#4c72b0", "#dd8452"])
    axes[1].set_xticks(np.arange(4)); axes[1].set_xticklabels(["Phase 0", "Phase 1", "Phase 2", "Phase 3 (hist bnd)"])
    axes[1].set_ylabel("Foot World Vel RMSE (m/s)"); axes[1].set_title("CAWD Step 10k: 4-Phase Foot Velocity RMSE"); axes[1].grid(True, alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(OUT_DIR / "cawd_4phase_comparison.png", dpi=160); plt.close(fig)

    # Render 3 matched comparison videos (Reference vs F_cawd step 10k)
    vdir = OUT_DIR / "videos"; vdir.mkdir(exist_ok=True)
    for mid in ["001212", "M010213", "012698"]:
        p = DATA_ROOT / "new_joint_vecs" / f"{mid}.npy"
        if not p.exists(): continue
        raw_np = np.load(p)[:, :67].astype(np.float32)
        T = (min(raw_np.shape[0], 196) // 4) * 4
        raw_t = torch.from_numpy(raw_np[:T]).unsqueeze(0).to(device)
        with torch.no_grad():
            ref_w = recover_from_ric(raw_t, 22)[0].cpu().numpy()
            pred_w = cawd_to_world_joints(cawd_norm.denormalize(ae(cawd_norm.normalize(ric_to_cawd(raw_t, lam=DEFAULT_LAMBDA)))), lam=DEFAULT_LAMBDA)[0].cpu().numpy()
        all_j = np.concatenate([ref_w, pred_w], axis=0)
        lo, hi = all_j.min(axis=(0, 1)), all_j.max(axis=(0, 1))
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), dpi=90)
        writer = FFMpegWriter(fps=20)
        with writer.saving(fig, str(vdir / f"{mid}_cawd_comparison.mp4"), dpi=90):
            for t in range(T):
                for ax, title, w in [(axes[0], "Reference", ref_w), (axes[1], "F_cawd (10k)", pred_w)]:
                    ax.clear(); ax.set_xlim(lo[0]-0.25, hi[0]+0.25); ax.set_ylim(lo[2]-0.25, hi[2]+0.25); ax.set_aspect("equal")
                    ax.set_title(f"{title} (t={t})")
                    for chain in t2m_kinematic_chain: ax.plot(w[t, chain, 0], w[t, chain, 2], "-o", markersize=2.5, linewidth=1.6)
                    ax.scatter(w[t, FEET_IDX, 0], w[t, FEET_IDX, 2], c="red", s=18, zorder=5)
                fig.suptitle(f"CAWD (λ=0.10) Reconstruction: {mid}", fontweight="bold"); fig.tight_layout(); writer.grab_frame()
        plt.close(fig)
    print("\n=== CAWD AE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
