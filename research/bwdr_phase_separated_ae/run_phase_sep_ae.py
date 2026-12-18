"""Phase-separated BWDR AE training (Arms C, D, E) and unified 5-arm evaluation."""

import argparse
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
from utils.bwdr import BWDRNormalizer, bwdr_to_ric, bwdr_to_world_joints, ric_to_bwdr
from utils.bwdr_losses import compute_bwdr_phase_separated_loss
from utils.motion_process import recover_from_ric, t2m_kinematic_chain

sys.path.insert(0, str(ROOT / "research" / "bwdr_ae_pilot"))
import physmard_bwdr_boundary_audit as b_audit

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
STATS_PATH = ROOT / "research" / "bwdr_ae_pilot" / "results" / "bwdr_stats.npz"
AB_CKPT_DIR = Path("/disk4/jaehoon/bwdr_posvel_ae_20261219")
CDE_CKPT_DIR = Path("/disk4/jaehoon/bwdr_phase_sep_ae_20261219")
OUT_DIR = ROOT / "research" / "bwdr_phase_separated_ae" / "results"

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


def grad_vec(loss_tensor: torch.Tensor, params: list) -> torch.Tensor:
    gs = torch.autograd.grad(loss_tensor, params, retain_graph=True, allow_unused=True)
    return torch.cat([(g.detach().reshape(-1) if g is not None else p.new_zeros(p.numel())) for g, p in zip(gs, params)])


def train_arm(arm_name: str, device: torch.device):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CDE_CKPT_DIR.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    _, train_motions = load_split_motions(DATA_ROOT / "train.txt", WINDOW_SIZE)
    val_ids, val_motions = load_split_motions(DATA_ROOT / "val.txt", WINDOW_SIZE)
    eval_ids, eval_motions = val_ids[:128], val_motions[:128]

    stats = np.load(STATS_PATH)
    bwdr_norm = BWDRNormalizer(stats["phase_mean"], stats["phase_std"], block_size=4, phase_specific=True).to(device)
    nat_mean_t = torch.from_numpy(np.load(DATA_ROOT / "Mean.npy")[:67].astype(np.float32)).to(device)
    nat_std_t = torch.from_numpy(np.load(DATA_ROOT / "Std.npy")[:67].astype(np.float32)).to(device)

    rng = np.random.default_rng(SEED)
    train_batches = sample_batch_indices(train_motions, N_UPDATES, BATCH_SIZE, WINDOW_SIZE, rng)
    val_batches = sample_batch_indices(val_motions, 16, BATCH_SIZE, WINDOW_SIZE, rng)

    ae = AE_models["AE_Model"](input_width=67).to(device)
    params = [p for p in ae.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(ae.parameters(), lr=LR, betas=(0.9, 0.99), weight_decay=0.0)

    is_native = arm_name == "E_native"
    w_pos = 0.5 if arm_name == "C_phase_sep" else 0.0
    w_int = 0.4
    w_bnd = 0.015

    def make_batch(src, m_ids, starts):
        raw = np.stack([src[m][s : s + WINDOW_SIZE] for m, s in zip(m_ids, starts)], axis=0)
        raw_t = torch.from_numpy(raw).to(device)
        if is_native:
            return (raw_t - nat_mean_t) / nat_std_t
        return bwdr_norm.normalize(ric_to_bwdr(raw_t, block_size=4))

    def compute_loss(pred, tgt):
        if is_native:
            lr_v = F.smooth_l1_loss(pred, tgt)
            le_v = F.smooth_l1_loss(pred[..., 4:67], tgt[..., 4:67])
            ln = lr_v + le_v
            z = ln.new_zeros(())
            return ln, {"native_rec": lr_v, "native_exp": le_v, "native": ln, "position": z, "interior": z, "boundary": z, "total": ln}
        return compute_bwdr_phase_separated_loss(
            pred, tgt, bwdr_norm, w_position=w_pos, w_interior=w_int, w_boundary=w_bnd
        )

    def eval_val():
        ae.eval()
        acc = {"native_rec": [], "native_exp": [], "native": [], "position": [], "interior": [], "boundary": [], "total": []}
        with torch.no_grad():
            for m_ids, starts in val_batches:
                x = make_batch(val_motions, m_ids, starts)
                _, comp = compute_loss(ae(x), x)
                for k in acc:
                    acc[k].append(float(comp[k].item()))
        return {k: float(np.mean(v)) for k, v in acc.items()}

    history, grad_logs, ckpt_hashes = [], [], {}
    t0 = time.time()
    print(f"\n=== Training {arm_name} ({N_UPDATES} updates) ===", flush=True)

    for step in range(1, N_UPDATES + 1):
        ae.train()
        cur_lr = LR * min(1.0, float(step) / float(WARMUP_ITER))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        m_ids, starts = train_batches[step - 1]
        x = make_batch(train_motions, m_ids, starts)
        loss, comp = compute_loss(ae(x), x)

        if step % GRAD_LOG_EVERY == 0 or step == 1:
            g_nat = grad_vec(comp["native"], params)
            rec = {"step": step, "grad_norm_native": float(torch.linalg.norm(g_nat).item())}
            if not is_native:
                g_int = grad_vec(w_int * comp["interior"], params)
                g_bnd = grad_vec(w_bnd * comp["boundary"], params)
                rec["grad_norm_w_interior"] = float(torch.linalg.norm(g_int).item())
                rec["grad_norm_w_boundary"] = float(torch.linalg.norm(g_bnd).item())
                rec["cos_nat_int"] = float(F.cosine_similarity(g_nat, g_int, dim=0).item())
                rec["cos_nat_bnd"] = float(F.cosine_similarity(g_nat, g_bnd, dim=0).item())
                rec["cos_int_bnd"] = float(F.cosine_similarity(g_int, g_bnd, dim=0).item())
                if w_pos > 0:
                    g_pos = grad_vec(w_pos * comp["position"], params)
                    rec["grad_norm_w_position"] = float(torch.linalg.norm(g_pos).item())
                    rec["cos_pos_int"] = float(F.cosine_similarity(g_pos, g_int, dim=0).item())
                    rec["cos_pos_bnd"] = float(F.cosine_similarity(g_pos, g_bnd, dim=0).item())
            grad_logs.append(rec)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % LOG_EVERY == 0 or step == N_UPDATES:
            val_c = eval_val()
            history.append({"step": step, "lr": cur_lr, "train": {k: float(v.item()) for k, v in comp.items()}, "val": val_c})
            print(
                f"  [{arm_name}] step={step:5d}: tr={comp['total'].item():.4f} val={val_c['total']:.4f} "
                f"(nat={val_c['native']:.4f}, pos={val_c['position']:.4f}, int={val_c['interior']:.4f}, bnd={val_c['boundary']:.4f}) "
                f"[{time.time()-t0:.1f}s]",
                flush=True,
            )

        if step in SAVE_STEPS:
            ckpt_p = CDE_CKPT_DIR / f"{arm_name}_step{step}.pt"
            torch.save({"ae": ae.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "arm": arm_name}, ckpt_p)
            ckpt_hashes[str(step)] = {"path": str(ckpt_p), "sha256": sha256(ckpt_p)}

    # Export step-10k prediction arrays on the 128-motion panel
    ae.eval()
    N, T_max = len(eval_ids), 196
    ref_arr = np.zeros((N, T_max, 67), dtype=np.float32)
    pred_arr = np.zeros((N, T_max, 67), dtype=np.float32)
    lengths = np.zeros((N,), dtype=np.int32)
    with torch.no_grad():
        for i, raw_np in enumerate(eval_motions):
            T = (min(raw_np.shape[0], 196) // 4) * 4
            lengths[i] = T
            raw_t = torch.from_numpy(raw_np[:T]).unsqueeze(0).to(device)
            if is_native:
                x_n = (raw_t - nat_mean_t) / nat_std_t
                pred_ric = ae(x_n) * nat_std_t + nat_mean_t
                ref_arr[i, :T] = raw_np[:T]
                pred_arr[i, :T] = pred_ric[0].cpu().numpy()
            else:
                y_ref = ric_to_bwdr(raw_t, block_size=4)
                y_pred = bwdr_norm.denormalize(ae(bwdr_norm.normalize(y_ref)))
                ref_arr[i, :T] = y_ref[0].cpu().numpy()
                pred_arr[i, :T] = y_pred[0].cpu().numpy()

    npz_p = OUT_DIR / f"{arm_name}_step10000_predictions.npz"
    np.savez_compressed(npz_p, reference=ref_arr, prediction=pred_arr, lengths=lengths, motion_ids=np.asarray(eval_ids))

    log_out = {
        "arm": arm_name,
        "config": {"seed": SEED, "batch_size": BATCH_SIZE, "window_size": WINDOW_SIZE, "updates": N_UPDATES, "warmup": WARMUP_ITER, "lr": LR, "w_pos": w_pos, "w_int": w_int, "w_bnd": w_bnd},
        "checkpoints": ckpt_hashes,
        "predictions_npz": {"path": str(npz_p), "sha256": sha256(npz_p)},
        "history": history,
        "grad_logs": grad_logs,
    }
    (OUT_DIR / f"{arm_name}_train_log.json").write_text(json.dumps(log_out, indent=2) + "\n")
    print(f"=== {arm_name} COMPLETE ===", flush=True)


def evaluate_model_on_panel(arm_name, step, ae, is_native, eval_ids, eval_motions, bwdr_norm, nat_mean_t, nat_std_t, device):
    ae.eval()
    per_motion = []
    sq_pos, n_pos = 0.0, 0
    sq_rel, n_rel = 0.0, 0
    sq_rxz, sq_r3d, sq_yaw, n_root = 0.0, 0.0, 0.0, 0
    sq_rvel, sq_avel, n_vel = 0.0, 0.0, 0
    sq_acc, n_acc = 0.0, 0
    vel_int_l, vel_bnd_l = [], []
    stick_int_l, stick_bnd_l, stick_all_l = [], [], []
    audit_c, audit_v, audit_m = [], [], []

    with torch.no_grad():
        for mid, raw_np in zip(eval_ids, eval_motions):
            T = (min(raw_np.shape[0], 196) // 4) * 4
            raw_t = torch.from_numpy(raw_np[:T]).unsqueeze(0).to(device)
            ref_w = recover_from_ric(raw_t, 22)[0].cpu().numpy()

            if is_native:
                x_n = (raw_t - nat_mean_t) / nat_std_t
                pred_ric = ae(x_n) * nat_std_t + nat_mean_t
                pred_w = recover_from_ric(pred_ric, 22)[0].cpu().numpy()
                pred_ric_1d = pred_ric[0]
            else:
                y_ref = ric_to_bwdr(raw_t, block_size=4)
                y_pred = bwdr_norm.denormalize(ae(bwdr_norm.normalize(y_ref)))
                pred_w = bwdr_to_world_joints(y_pred, block_size=4)[0].cpu().numpy()
                pred_ric_1d = bwdr_to_ric(y_pred, block_size=4)[0]
                c, v_b, m_b = b_audit.audit(y_ref[0].cpu().numpy().astype(np.float64), y_pred[0].cpu().numpy().astype(np.float64))
                audit_c.append(c)
                audit_v.append(v_b)
                audit_m.append(m_b)

            ref_yaw = torch.cumsum(torch.cat((raw_t.new_zeros((1,)), raw_t[0, :-1, 0]), dim=0), dim=0).cpu().numpy() * 2.0
            pred_yaw = torch.cumsum(torch.cat((pred_ric_1d.new_zeros((1,)), pred_ric_1d[:-1, 0]), dim=0), dim=0).cpu().numpy() * 2.0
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

            is_bnd = ((np.arange(T - 1) + 1) % 4) == 0
            is_int = ~is_bnd
            f_err = np.linalg.norm(vel_err[:, FEET_IDX], axis=-1)
            vel_int_l.append(f_err[is_int].reshape(-1))
            vel_bnd_l.append(f_err[is_bnd].reshape(-1))

            ref_fy = np.minimum(ref_w[:-1, FEET_IDX, 1], ref_w[1:, FEET_IDX, 1])
            ref_fxz = np.linalg.norm(ref_vel[:, FEET_IDX][:, :, [0, 2]], axis=-1)
            gmask = (ref_fy < 0.08) & (ref_fxz < 0.15)
            smask = (ref_fy < 0.08) & (ref_fxz < 0.05)
            pf_cm = np.linalg.norm(pred_vel[:, FEET_IDX][:, :, [0, 2]], axis=-1) * 100.0
            if np.any(smask):
                stick_all_l.append(pf_cm[smask])
                if np.any(smask & is_int[:, None]):
                    stick_int_l.append(pf_cm[smask & is_int[:, None]])
                if np.any(smask & is_bnd[:, None]):
                    stick_bnd_l.append(pf_cm[smask & is_bnd[:, None]])

            r_spd = np.linalg.norm(pred_vel[:, 0, [0, 2]], axis=-1)
            rr_spd = np.linalg.norm(ref_vel[:, 0, [0, 2]], axis=-1)
            fy = pred_w[:, FEET_IDX, 1]
            per_motion.append({
                "arm": arm_name, "step": step, "motion_id": mid, "frames": T,
                "world_pos_rmse_m": float(np.sqrt(np.mean((pred_w - ref_w) ** 2))),
                "root_rel_pos_rmse_m": float(np.sqrt(np.mean((pred_rel - ref_rel) ** 2))),
                "root_xz_err_m": float(np.sqrt(np.mean((pred_w[:, 0, [0, 2]] - ref_w[:, 0, [0, 2]]) ** 2))),
                "root_3d_err_m": float(np.sqrt(np.mean((pred_w[:, 0] - ref_w[:, 0]) ** 2))),
                "root_heading_rmse_rad": float(np.sqrt(np.mean(yaw_diff ** 2))),
                "root_vel_rmse_m_s": float(np.sqrt(np.mean(vel_err[:, 0] ** 2))),
                "all_joint_vel_rmse_m_s": float(np.sqrt(np.mean(vel_err ** 2))),
                "acc_rmse_m_s2": float(np.sqrt(np.mean(acc_err ** 2))),
                "foot_vel_int_rmse_m_s": float(np.sqrt(np.mean(f_err[is_int] ** 2))),
                "foot_vel_bnd_rmse_m_s": float(np.sqrt(np.mean(f_err[is_bnd] ** 2))),
                "foot_jerk_ratio": float(np.linalg.norm(pred_jerk[:, FEET_IDX]) / max(np.linalg.norm(ref_jerk[:, FEET_IDX]), 1e-8)),
                "root_travel_m": float((r_spd / FPS).sum()), "ref_root_travel_m": float((rr_spd / FPS).sum()),
                "swing_foot_speed_m_s": float(np.linalg.norm(pred_vel[:, FEET_IDX], axis=-1)[~gmask].mean()) if np.any(~gmask) else float("nan"),
                "ref_swing_foot_speed_m_s": float(np.linalg.norm(ref_vel[:, FEET_IDX], axis=-1)[~gmask].mean()) if np.any(~gmask) else float("nan"),
                "whole_body_speed_m_s": float(np.linalg.norm(pred_vel, axis=-1).mean()),
                "ref_whole_body_speed_m_s": float(np.linalg.norm(ref_vel, axis=-1).mean()),
                "upper_body_speed_m_s": float(np.linalg.norm(pred_vel[:, UPPER_IDX], axis=-1).mean()),
                "ref_upper_body_speed_m_s": float(np.linalg.norm(ref_vel[:, UPPER_IDX], axis=-1).mean()),
                "foot_pen_mean_m": float(np.maximum(0.0, -fy).mean()),
                "foot_pen_frac": float((fy < 0.0).mean()),
            })

    vi, vb = np.concatenate(vel_int_l), np.concatenate(vel_bnd_l)
    sa, si, sb = np.concatenate(stick_all_l), np.concatenate(stick_int_l), np.concatenate(stick_bnd_l)
    fi_r, fb_r = float(np.sqrt(np.mean(vi ** 2))), float(np.sqrt(np.mean(vb ** 2)))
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
        "boundary_to_interior_ratio": float(fb_r / max(fi_r, 1e-8)),
        "sticking_all": {"mean": float(sa.mean()), "sd": float(sa.std()), "q50": float(np.median(sa)), "q90": float(np.quantile(sa, 0.90)), "q95": float(np.quantile(sa, 0.95))},
        "sticking_int": {"mean": float(si.mean()), "sd": float(si.std()), "q50": float(np.median(si)), "q90": float(np.quantile(si, 0.90)), "q95": float(np.quantile(si, 0.95))},
        "sticking_bnd": {"mean": float(sb.mean()), "sd": float(sb.std()), "q50": float(np.median(sb)), "q90": float(np.quantile(sb, 0.90)), "q95": float(np.quantile(sb, 0.95))},
    }
    pm_keys = [k for k in per_motion[0] if k not in ("arm", "step", "motion_id", "frames")]
    pm_mean = {k: float(np.nanmean([r[k] for r in per_motion])) for k in pm_keys}
    pm_sd = {k: float(np.nanstd([r[k] for r in per_motion])) for k in pm_keys}
    b_dec = None if is_native else b_audit.summarize(np.concatenate(audit_c, axis=1), np.concatenate(audit_v), np.concatenate(audit_m))
    return {"pooled": pooled, "per_motion_mean": pm_mean, "per_motion_sd": pm_sd, "boundary_audit": b_dec}, per_motion


def bootstrap_ci(diff_arr: np.ndarray, rng: np.random.Generator, n_boot: int = 2000):
    n = len(diff_arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff_arr[idx].mean(axis=1)
    return {"mean": float(diff_arr.mean()), "ci_low": float(np.quantile(means, 0.025)), "ci_high": float(np.quantile(means, 0.975))}


def eval_all(device: torch.device):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    val_ids, val_motions = load_split_motions(DATA_ROOT / "val.txt", WINDOW_SIZE)
    eval_ids, eval_motions = val_ids[:128], val_motions[:128]
    stats = np.load(STATS_PATH)
    bwdr_norm = BWDRNormalizer(stats["phase_mean"], stats["phase_std"], block_size=4, phase_specific=True).to(device)
    nat_mean_t = torch.from_numpy(np.load(DATA_ROOT / "Mean.npy")[:67].astype(np.float32)).to(device)
    nat_std_t = torch.from_numpy(np.load(DATA_ROOT / "Std.npy")[:67].astype(np.float32)).to(device)

    arms_cfg = [
        ("A_baseline_bwdr", AB_CKPT_DIR, False),
        ("B_posvel_bwdr", AB_CKPT_DIR, False),
        ("C_phase_sep", CDE_CKPT_DIR, False),
        ("D_phase_sep_nopos", CDE_CKPT_DIR, False),
        ("E_native", CDE_CKPT_DIR, True),
    ]

    all_eval = {}
    ckpt_csv_rows = []
    pm_10k_by_arm = {}
    all_pm_10k_rows = []
    models_10k = {}

    for arm_name, cdir, is_nat in arms_cfg:
        all_eval[arm_name] = {}
        for step in SAVE_STEPS:
            ckpt_p = cdir / f"{arm_name}_step{step}.pt"
            ae = AE_models["AE_Model"](input_width=67).to(device).eval()
            blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            ae.load_state_dict(blob["ae"], strict=True)
            ev, pm = evaluate_model_on_panel(arm_name, step, ae, is_nat, eval_ids, eval_motions, bwdr_norm, nat_mean_t, nat_std_t, device)
            all_eval[arm_name][str(step)] = ev
            p = ev["pooled"]
            ckpt_csv_rows.append({
                "arm": arm_name, "step": step,
                "world_pos_rmse_m": p["world_pos_rmse_m"], "root_rel_pos_rmse_m": p["root_rel_pos_rmse_m"],
                "root_xz_err_m": p["root_xz_err_m"], "root_vel_rmse_m_s": p["root_vel_rmse_m_s"],
                "root_heading_rmse_rad": p["root_heading_rmse_rad"], "all_joint_vel_rmse_m_s": p["all_joint_vel_rmse_m_s"],
                "acc_rmse_m_s2": p["acc_rmse_m_s2"], "foot_vel_int_rmse_m_s": p["foot_vel_int_rmse_m_s"],
                "foot_vel_bnd_rmse_m_s": p["foot_vel_bnd_rmse_m_s"], "bnd_int_ratio": p["boundary_to_interior_ratio"],
                "stick_int_mean": p["sticking_int"]["mean"], "stick_bnd_mean": p["sticking_bnd"]["mean"],
                "stick_bnd_q90": p["sticking_bnd"]["q90"], "stick_bnd_q95": p["sticking_bnd"]["q95"],
                "root_travel_m": ev["per_motion_mean"]["root_travel_m"],
                "swing_foot_speed_m_s": ev["per_motion_mean"]["swing_foot_speed_m_s"],
                "whole_body_speed_m_s": ev["per_motion_mean"]["whole_body_speed_m_s"],
                "foot_jerk_ratio": ev["per_motion_mean"]["foot_jerk_ratio"],
                "foot_pen_mean_m": ev["per_motion_mean"]["foot_pen_mean_m"],
            })
            if step == 10000:
                pm_10k_by_arm[arm_name] = pm
                all_pm_10k_rows.extend(pm)
                models_10k[arm_name] = (ae, is_nat)
            print(f"Evaluated {arm_name} step {step}: int={p['foot_vel_int_rmse_m_s']:.4f}, bnd={p['foot_vel_bnd_rmse_m_s']:.4f}, stick_bnd={p['sticking_bnd']['mean']:.2f}", flush=True)

    # Paired statistical analysis across 128 motions at step 10k
    rng = np.random.default_rng(SEED)
    paired_stats = {}
    metrics_cmp = ["foot_vel_bnd_rmse_m_s", "foot_vel_int_rmse_m_s", "world_pos_rmse_m", "root_xz_err_m", "all_joint_vel_rmse_m_s"]
    for cand in ("C_phase_sep", "D_phase_sep_nopos"):
        for base in ("A_baseline_bwdr", "B_posvel_bwdr", "E_native"):
            key = f"{cand}_vs_{base}"
            paired_stats[key] = {}
            for m in metrics_cmp:
                vc = np.array([r[m] for r in pm_10k_by_arm[cand]])
                vb = np.array([r[m] for r in pm_10k_by_arm[base]])
                diff = vc - vb  # negative = cand better
                paired_stats[key][m] = {
                    "n_improved": int((diff < 0).sum()),
                    "n_worsened": int((diff > 0).sum()),
                    **bootstrap_ci(diff, rng),
                }
            # Simultaneous interior + boundary improvement
            di = np.array([r["foot_vel_int_rmse_m_s"] for r in pm_10k_by_arm[cand]]) - np.array([r["foot_vel_int_rmse_m_s"] for r in pm_10k_by_arm[base]])
            db = np.array([r["foot_vel_bnd_rmse_m_s"] for r in pm_10k_by_arm[cand]]) - np.array([r["foot_vel_bnd_rmse_m_s"] for r in pm_10k_by_arm[base]])
            paired_stats[key]["simultaneous_int_and_bnd_improved"] = int(((di < 0) & (db < 0)).sum())

    # Top-5% extreme-error motion contribution
    extreme_contrib = {}
    for arm_name, pm in pm_10k_by_arm.items():
        eb = np.array([r["foot_vel_bnd_rmse_m_s"] for r in pm])
        top_k = max(1, int(np.ceil(0.05 * len(eb))))
        idx_top = np.argsort(eb)[-top_k:]
        extreme_contrib[arm_name] = {
            "top5pct_n": top_k,
            "mean_all": float(eb.mean()),
            "mean_without_top5pct": float(np.delete(eb, idx_top).mean()),
            "top5pct_sq_energy_share": float((eb[idx_top] ** 2).sum() / max((eb ** 2).sum(), 1e-12)),
        }

    with (OUT_DIR / "five_arm_checkpoints.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ckpt_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(ckpt_csv_rows)

    with (OUT_DIR / "five_arm_per_motion_step10000.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_pm_10k_rows[0].keys()))
        w.writeheader()
        w.writerows(all_pm_10k_rows)

    (OUT_DIR / "five_arm_evaluation.json").write_text(json.dumps({
        "evaluations": all_eval,
        "paired_comparisons_10k": paired_stats,
        "extreme_motion_contributions_10k": extreme_contrib,
    }, indent=2) + "\n")

    # Comparison Plot
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    arm_styles = [
        ("A_baseline_bwdr", "#1f77b4", "A: Baseline BWDR"),
        ("B_posvel_bwdr", "#ff7f0e", "B: Pos-Vel BWDR"),
        ("C_phase_sep", "#2ca02c", "C: Phase-Sep BWDR"),
        ("D_phase_sep_nopos", "#9467bd", "D: Phase-Sep NoPos"),
        ("E_native", "#7f7f7f", "E: Native Control"),
    ]
    steps_i = list(SAVE_STEPS)
    for arm_name, col, lbl in arm_styles:
        axes[0].plot(steps_i, [all_eval[arm_name][str(s)]["pooled"]["foot_vel_bnd_rmse_m_s"] for s in steps_i], "-o", color=col, label=lbl, linewidth=2)
        axes[1].plot(steps_i, [all_eval[arm_name][str(s)]["pooled"]["foot_vel_int_rmse_m_s"] for s in steps_i], "-s", color=col, label=lbl, linewidth=2)
    axes[0].set_title("Boundary Foot Vel RMSE"); axes[0].set_xlabel("Update"); axes[0].set_ylabel("RMSE (m/s)"); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_title("Interior Foot Vel RMSE"); axes[1].set_xlabel("Update"); axes[1].set_ylabel("RMSE (m/s)"); axes[1].grid(True, alpha=0.3)

    x_a = np.arange(len(arm_styles))
    si_v = [all_eval[a]["10000"]["pooled"]["sticking_int"]["mean"] for a, _, _ in arm_styles]
    sb_v = [all_eval[a]["10000"]["pooled"]["sticking_bnd"]["mean"] for a, _, _ in arm_styles]
    axes[2].bar(x_a - 0.18, si_v, width=0.35, label="Interior Sticking", color="#4c72b0")
    axes[2].bar(x_a + 0.18, sb_v, width=0.35, label="Boundary Sticking", color="#dd8452")
    axes[2].set_xticks(x_a); axes[2].set_xticklabels(["A", "B", "C", "D", "E"])
    axes[2].set_ylabel("Mean Sticking Speed (cm/s)"); axes[2].set_title("Step 10k Sticking Speed (Int vs Bnd)")
    axes[2].grid(True, alpha=0.3, axis="y"); axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "phase_sep_5arm_comparison.png", dpi=160)
    plt.close(fig)

    # Render 5 matched comparison videos across Reference + all 5 arms
    vdir = OUT_DIR / "videos"
    vdir.mkdir(exist_ok=True)
    vid_targets = [("001212", DATA_ROOT / "new_joint_vecs" / "001212.npy"),
                   ("M010213", DATA_ROOT / "new_joint_vecs" / "M010213.npy")]
    for mid, raw_np in zip(eval_ids[:3], eval_motions[:3]):
        vid_targets.append((mid, raw_np))

    for item in vid_targets:
        mid = item[0]
        raw_np = np.load(item[1])[:, :67].astype(np.float32) if isinstance(item[1], Path) else item[1]
        T = (min(raw_np.shape[0], 196) // 4) * 4
        raw_t = torch.from_numpy(raw_np[:T]).unsqueeze(0).to(device)
        with torch.no_grad():
            panels = [("Reference", recover_from_ric(raw_t, 22)[0].cpu().numpy())]
            for arm_name, _, lbl in arm_styles:
                ae_m, is_nat = models_10k[arm_name]
                if is_nat:
                    w = recover_from_ric(ae_m((raw_t - nat_mean_t) / nat_std_t) * nat_std_t + nat_mean_t, 22)[0].cpu().numpy()
                else:
                    y_n = bwdr_norm.normalize(ric_to_bwdr(raw_t, block_size=4))
                    w = bwdr_to_world_joints(bwdr_norm.denormalize(ae_m(y_n)), block_size=4)[0].cpu().numpy()
                panels.append((lbl, w))

        all_j = np.concatenate([w for _, w in panels], axis=0)
        lo, hi = all_j.min(axis=(0, 1)), all_j.max(axis=(0, 1))
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.5), dpi=90)
        axes_f = axes.reshape(-1)
        writer = FFMpegWriter(fps=20)
        with writer.saving(fig, str(vdir / f"{mid}_5arm_comparison.mp4"), dpi=90):
            for t in range(T):
                for ax, (title, w) in zip(axes_f, panels):
                    ax.clear()
                    ax.set_xlim(lo[0] - 0.25, hi[0] + 0.25)
                    ax.set_ylim(lo[2] - 0.25, hi[2] + 0.25)
                    ax.set_aspect("equal")
                    ax.set_title(f"{title} (t={t})", fontsize=9)
                    pts = w[t]
                    for chain in t2m_kinematic_chain:
                        ax.plot(pts[chain, 0], pts[chain, 2], "-o", markersize=2, linewidth=1.4)
                    ax.scatter(pts[FEET_IDX, 0], pts[FEET_IDX, 2], c="red", s=16, zorder=5)
                fig.suptitle(f"5-Arm AE Reconstruction Comparison: {mid}", fontweight="bold")
                fig.tight_layout()
                writer.grab_frame()
        plt.close(fig)
    print("\n=== 5-ARM EVALUATION COMPLETE ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["C_phase_sep", "D_phase_sep_nopos", "E_native", "eval_all"])
    args = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.mode == "eval_all":
        eval_all(device)
    else:
        train_arm(args.mode, device)


if __name__ == "__main__":
    main()
