"""Frozen AE parameter-gradient calibration and update-geometry verification for BWDR."""

import csv
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from utils.bwdr import BWDRNormalizer, bwdr_to_ric, bwdr_to_world_joints, ric_to_bwdr
from utils.bwdr_losses import DISP_SCALE, POS_SCALE, W_DISPLACEMENT, W_POSITION
from utils.motion_process import recover_from_ric

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
STATS_PATH = ROOT / "research" / "bwdr_ae_pilot" / "results" / "bwdr_stats.npz"
CKPT_DIR = Path("/disk4/jaehoon/bwdr_posvel_ae_20261219")
OUT_DIR = ROOT / "research" / "bwdr_phase_gradient_calibration" / "results"

SEED = 3407
BATCH_SIZE = 256
WINDOW_SIZE = 64
N_TRAIN_BATCHES = 16
N_VAL_BATCHES = 8
FPS = 20.0
FEET_IDX = [7, 8, 10, 11]

COMP_NAMES = ["native", "position", "disp_pooled", "interior", "boundary"]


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


def sample_batches(motions, n_batches: int, rng: np.random.Generator, bwdr_norm: BWDRNormalizer, device: torch.device):
    batches = []
    n_mot = len(motions)
    for _ in range(n_batches):
        m_ids = rng.integers(0, n_mot, size=BATCH_SIZE)
        starts = [rng.integers(0, motions[m].shape[0] - WINDOW_SIZE + 1) for m in m_ids]
        raw = np.stack([motions[m][s : s + WINDOW_SIZE] for m, s in zip(m_ids, starts)], axis=0)
        raw_t = torch.from_numpy(raw).to(device)
        with torch.no_grad():
            y_norm = bwdr_norm.normalize(ric_to_bwdr(raw_t, block_size=4))
        batches.append((raw_t, y_norm))
    return batches


def compute_all_components(pred_norm: torch.Tensor, target_norm: torch.Tensor, bwdr_norm: BWDRNormalizer):
    T = pred_norm.shape[1]
    loss_native = F.smooth_l1_loss(pred_norm, target_norm) + F.smooth_l1_loss(pred_norm[..., 4:67], target_norm[..., 4:67])

    pred_raw = bwdr_norm.denormalize(pred_norm)
    tgt_raw = bwdr_norm.denormalize(target_norm)
    w_pred = bwdr_to_world_joints(pred_raw, block_size=4)
    w_tgt = bwdr_to_world_joints(tgt_raw, block_size=4)

    rel_pred = w_pred.clone()
    rel_pred[..., 0] = rel_pred[..., 0] - w_pred[..., :1, 0]
    rel_pred[..., 2] = rel_pred[..., 2] - w_pred[..., :1, 2]
    rel_tgt = w_tgt.clone()
    rel_tgt[..., 0] = rel_tgt[..., 0] - w_tgt[..., :1, 0]
    rel_tgt[..., 2] = rel_tgt[..., 2] - w_tgt[..., :1, 2]
    loss_pos = (rel_pred - rel_tgt).square().mean() / (POS_SCALE ** 2)

    disp_sq = ((w_pred[:, 1:] - w_pred[:, :-1]) - (w_tgt[:, 1:] - w_tgt[:, :-1])).square() / (DISP_SCALE ** 2)
    is_bnd = ((torch.arange(T - 1, device=pred_norm.device) + 1) % 4) == 0
    is_int = ~is_bnd

    return {
        "native": loss_native,
        "position": loss_pos,
        "disp_pooled": disp_sq.mean(),
        "interior": disp_sq[:, is_int].mean(),
        "boundary": disp_sq[:, is_bnd].mean(),
    }


def layer_group_name(param_name: str) -> str:
    if param_name.startswith("encoder.model.0."):
        return "enc_in"
    if param_name.startswith("encoder.model.1."):
        return "enc_down0"
    if param_name.startswith("encoder.model.2."):
        return "enc_down1"
    if param_name.startswith("encoder.model.3."):
        return "enc_out"
    if param_name.startswith("decoder.model.0."):
        return "dec_in"
    if param_name.startswith("decoder.model.1."):
        return "dec_up0"
    if param_name.startswith("decoder.model.2."):
        return "dec_up1"
    if param_name.startswith("decoder.model.3.") or param_name.startswith("decoder.model.5."):
        return "dec_out"
    return "other"


def cosine_matrix(vecs: dict) -> list:
    mat = []
    for a in COMP_NAMES:
        row = []
        va = vecs[a]
        na = torch.linalg.norm(va).clamp(min=1e-12)
        for b in COMP_NAMES:
            vb = vecs[b]
            nb = torch.linalg.norm(vb).clamp(min=1e-12)
            row.append(float(torch.dot(va, vb).item() / (na.item() * nb.item())))
        mat.append(row)
    return mat


def eval_physical_metrics_on_batches(ae, val_batches, bwdr_norm, device):
    ae.eval()
    sq_rel_pos, n_rel = 0.0, 0
    sq_root_xz, n_root = 0.0, 0
    sq_yaw = 0.0
    sq_root_vel, n_vel = 0.0, 0
    vel_int_list, vel_bnd_list = [], []
    stick_list, swing_list, wb_list = [], [], []
    loss_acc = {k: [] for k in COMP_NAMES}

    with torch.no_grad():
        for raw_t, y_norm in val_batches:
            pred_norm = ae(y_norm)
            comps = compute_all_components(pred_norm, y_norm, bwdr_norm)
            for k in COMP_NAMES:
                loss_acc[k].append(float(comps[k].item()))

            ref_w = recover_from_ric(raw_t, 22).cpu().numpy()
            pred_raw = bwdr_norm.denormalize(pred_norm)
            pred_w = bwdr_to_world_joints(pred_raw, block_size=4).cpu().numpy()
            pred_ric = bwdr_to_ric(pred_raw, block_size=4)

            ref_yaw = torch.cumsum(torch.cat((raw_t.new_zeros((raw_t.shape[0], 1)), raw_t[:, :-1, 0]), dim=1), dim=1).cpu().numpy() * 2.0
            pred_yaw = torch.cumsum(torch.cat((pred_ric.new_zeros((pred_ric.shape[0], 1)), pred_ric[:, :-1, 0]), dim=1), dim=1).cpu().numpy() * 2.0
            yaw_diff = np.arctan2(np.sin(pred_yaw - ref_yaw), np.cos(pred_yaw - ref_yaw))

            ref_rel = ref_w[:, :, 1:] - ref_w[:, :, :1]
            pred_rel = pred_w[:, :, 1:] - pred_w[:, :, :1]
            sq_rel_pos += float(np.sum((pred_rel - ref_rel) ** 2))
            n_rel += ref_rel.size

            sq_root_xz += float(np.sum((pred_w[:, :, 0, [0, 2]] - ref_w[:, :, 0, [0, 2]]) ** 2))
            sq_yaw += float(np.sum(yaw_diff ** 2))
            n_root += ref_w.shape[0] * ref_w.shape[1]

            ref_vel = np.diff(ref_w, axis=1) * FPS
            pred_vel = np.diff(pred_w, axis=1) * FPS
            vel_err = pred_vel - ref_vel
            sq_root_vel += float(np.sum(vel_err[:, :, 0] ** 2))
            n_vel += ref_vel.shape[0] * ref_vel.shape[1]

            is_bnd = ((np.arange(WINDOW_SIZE - 1) + 1) % 4) == 0
            is_int = ~is_bnd
            foot_err = np.linalg.norm(vel_err[:, :, FEET_IDX], axis=-1)
            vel_int_list.append(foot_err[:, is_int].reshape(-1))
            vel_bnd_list.append(foot_err[:, is_bnd].reshape(-1))

            ref_fy = np.minimum(ref_w[:, :-1, FEET_IDX, 1], ref_w[:, 1:, FEET_IDX, 1])
            ref_fxz = np.linalg.norm(ref_vel[:, :, FEET_IDX][:, :, :, [0, 2]], axis=-1)
            gmask = (ref_fy < 0.08) & (ref_fxz < 0.15)
            smask = (ref_fy < 0.08) & (ref_fxz < 0.05)
            pf_xz_cm = np.linalg.norm(pred_vel[:, :, FEET_IDX][:, :, :, [0, 2]], axis=-1) * 100.0
            if np.any(smask):
                stick_list.append(pf_xz_cm[smask])
            if np.any(~gmask):
                swing_list.append(np.linalg.norm(pred_vel[:, :, FEET_IDX], axis=-1)[~gmask])
            wb_list.append(np.linalg.norm(pred_vel, axis=-1).reshape(-1))

    return {
        "losses": {k: float(np.mean(v)) for k, v in loss_acc.items()},
        "foot_vel_int_rmse_m_s": float(np.sqrt(np.mean(np.concatenate(vel_int_list) ** 2))),
        "foot_vel_bnd_rmse_m_s": float(np.sqrt(np.mean(np.concatenate(vel_bnd_list) ** 2))),
        "root_rel_pos_rmse_m": float(np.sqrt(sq_rel_pos / n_rel)),
        "root_vel_rmse_m_s": float(np.sqrt(sq_root_vel / (n_vel * 3))),
        "root_xz_err_m": float(np.sqrt(sq_root_xz / (n_root * 2))),
        "root_heading_rmse_rad": float(np.sqrt(sq_yaw / n_root)),
        "sticking_speed_cm_s": float(np.concatenate(stick_list).mean()),
        "swing_foot_speed_m_s": float(np.concatenate(swing_list).mean()),
        "whole_body_speed_m_s": float(np.concatenate(wb_list).mean()),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    _, train_motions = load_split_motions(DATA_ROOT / "train.txt", WINDOW_SIZE)
    _, val_motions = load_split_motions(DATA_ROOT / "val.txt", WINDOW_SIZE)

    stats = np.load(STATS_PATH)
    bwdr_norm = BWDRNormalizer(stats["phase_mean"], stats["phase_std"], block_size=4, phase_specific=True).to(device)

    rng = np.random.default_rng(SEED + 77)
    train_batches = sample_batches(train_motions, N_TRAIN_BATCHES, rng, bwdr_norm, device)
    val_batches = sample_batches(val_motions, N_VAL_BATCHES, rng, bwdr_norm, device)

    checkpoints = [
        ("A_baseline_bwdr", 2000),
        ("A_baseline_bwdr", 5000),
        ("A_baseline_bwdr", 10000),
        ("B_posvel_bwdr", 2000),
        ("B_posvel_bwdr", 5000),
        ("B_posvel_bwdr", 10000),
    ]

    all_ckpt_stats = {}
    csv_rows = []
    calib_rows = []

    for arm, step in checkpoints:
        ckpt_path = CKPT_DIR / f"{arm}_step{step}.pt"
        print(f"\n=== Auditing {arm} step {step} ===", flush=True)
        ae = AE_models["AE_Model"](input_width=67).to(device).eval()
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ae.load_state_dict(blob["ae"], strict=True)
        named_params = [(n, p) for n, p in ae.named_parameters() if p.requires_grad]
        params = [p for _, p in named_params]
        enc_idx = [i for i, (n, _) in enumerate(named_params) if n.startswith("encoder.")]
        dec_idx = [i for i, (n, _) in enumerate(named_params) if n.startswith("decoder.")]
        layer_groups = {}
        for i, (n, _) in enumerate(named_params):
            layer_groups.setdefault(layer_group_name(n), []).append(i)

        param_norms = {k: [] for k in COMP_NAMES}
        enc_norms = {k: [] for k in COMP_NAMES}
        dec_norms = {k: [] for k in COMP_NAMES}
        out_norms = {k: [] for k in COMP_NAMES}
        layer_sq_acc = {k: {lg: 0.0 for lg in layer_groups} for k in COMP_NAMES}

        param_vec_sum = {k: None for k in COMP_NAMES}
        out_vec_sum = {k: None for k in COMP_NAMES}

        for _, y_norm in train_batches:
            pred_norm = ae(y_norm)
            pred_norm.retain_grad()
            comps = compute_all_components(pred_norm, y_norm, bwdr_norm)

            for idx_k, k in enumerate(COMP_NAMES):
                retain = idx_k < len(COMP_NAMES) - 1
                g_out = torch.autograd.grad(comps[k], pred_norm, retain_graph=True)[0]
                g_params = torch.autograd.grad(comps[k], params, retain_graph=retain)

                flat_p = torch.cat([g.reshape(-1) for g in g_params])
                flat_o = g_out.reshape(-1)
                param_norms[k].append(float(torch.linalg.norm(flat_p).item()))
                out_norms[k].append(float(torch.linalg.norm(flat_o).item()))

                e_sq = sum(float(g_params[i].square().sum().item()) for i in enc_idx)
                d_sq = sum(float(g_params[i].square().sum().item()) for i in dec_idx)
                enc_norms[k].append(float(np.sqrt(e_sq)))
                dec_norms[k].append(float(np.sqrt(d_sq)))

                for lg, idxs in layer_groups.items():
                    layer_sq_acc[k][lg] += sum(float(g_params[i].square().sum().item()) for i in idxs)

                param_vec_sum[k] = flat_p.detach() if param_vec_sum[k] is None else (param_vec_sum[k] + flat_p.detach())
                out_vec_sum[k] = flat_o.detach() if out_vec_sum[k] is None else (out_vec_sum[k] + flat_o.detach())

        # Empirical RMS norms and calibrated weights
        rms_param = {k: float(np.sqrt(np.mean(np.square(param_norms[k])))) for k in COMP_NAMES}
        rms_out = {k: float(np.sqrt(np.mean(np.square(out_norms[k])))) for k in COMP_NAMES}
        mean_param = {k: float(np.mean(param_norms[k])) for k in COMP_NAMES}
        sd_param = {k: float(np.std(param_norms[k])) for k in COMP_NAMES}

        # Batch-wise coefficient estimates for stability CV
        w_pos_b = [pn / max(pp, 1e-12) for pn, pp in zip(param_norms["native"], param_norms["position"])]
        w_int_b = [0.5 * pn / max(pi, 1e-12) for pn, pi in zip(param_norms["native"], param_norms["interior"])]
        w_bnd_b = [0.5 * pn / max(pb, 1e-12) for pn, pb in zip(param_norms["native"], param_norms["boundary"])]
        w_disp_b = [pn / max(pd, 1e-12) for pn, pd in zip(param_norms["native"], param_norms["disp_pooled"])]

        calib = {
            "w_pos_rms": float(rms_param["native"] / max(rms_param["position"], 1e-12)),
            "w_int_rms": float(0.5 * rms_param["native"] / max(rms_param["interior"], 1e-12)),
            "w_bnd_rms": float(0.5 * rms_param["native"] / max(rms_param["boundary"], 1e-12)),
            "w_disp_pooled_rms": float(rms_param["native"] / max(rms_param["disp_pooled"], 1e-12)),
            "w_pos_cv": float(np.std(w_pos_b) / max(np.mean(w_pos_b), 1e-12)),
            "w_int_cv": float(np.std(w_int_b) / max(np.mean(w_int_b), 1e-12)),
            "w_bnd_cv": float(np.std(w_bnd_b) / max(np.mean(w_bnd_b), 1e-12)),
            "w_disp_pooled_cv": float(np.std(w_disp_b) / max(np.mean(w_disp_b), 1e-12)),
        }
        calib_rows.append({"arm": arm, "step": step, **calib})

        layer_rms = {
            k: {lg: float(np.sqrt(layer_sq_acc[k][lg] / N_TRAIN_BATCHES)) for lg in layer_groups}
            for k in COMP_NAMES
        }

        all_ckpt_stats[f"{arm}_step{step}"] = {
            "param_rms": rms_param,
            "param_mean": mean_param,
            "param_sd": sd_param,
            "enc_rms": {k: float(np.sqrt(np.mean(np.square(enc_norms[k])))) for k in COMP_NAMES},
            "dec_rms": {k: float(np.sqrt(np.mean(np.square(dec_norms[k])))) for k in COMP_NAMES},
            "out_rms": rms_out,
            "param_cosine_matrix": cosine_matrix(param_vec_sum),
            "out_cosine_matrix": cosine_matrix(out_vec_sum),
            "layer_rms": layer_rms,
            "empirical_calibration": calib,
        }

        for k in COMP_NAMES:
            csv_rows.append({
                "arm": arm,
                "step": step,
                "component": k,
                "param_rms": rms_param[k],
                "param_mean": mean_param[k],
                "param_sd": sd_param[k],
                "enc_rms": all_ckpt_stats[f"{arm}_step{step}"]["enc_rms"][k],
                "dec_rms": all_ckpt_stats[f"{arm}_step{step}"]["dec_rms"][k],
                "out_rms": rms_out[k],
                "ratio_to_native_param": rms_param[k] / max(rms_param["native"], 1e-12),
                "ratio_to_native_out": rms_out[k] / max(rms_out["native"], 1e-12),
            })

    # Section 5: Update geometry & temporary perturbation verification on A_10k and B_10k
    perturbation_results = {}
    for arm in ("A_baseline_bwdr", "B_posvel_bwdr"):
        key = f"{arm}_step10000"
        cal = all_ckpt_stats[key]["empirical_calibration"]
        ckpt_path = CKPT_DIR / f"{arm}_step10000.pt"
        ae = AE_models["AE_Model"](input_width=67).to(device).eval()
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ae.load_state_dict(blob["ae"], strict=True)
        orig_state = {n: p.detach().clone() for n, p in ae.named_parameters()}
        params = [p for p in ae.parameters() if p.requires_grad]

        # Compute held-out mean gradients for each of the 5 individual losses
        ho_grads = {k: None for k in COMP_NAMES}
        for _, y_norm in val_batches:
            pred_norm = ae(y_norm)
            comps = compute_all_components(pred_norm, y_norm, bwdr_norm)
            for idx_k, k in enumerate(COMP_NAMES):
                gs = torch.autograd.grad(comps[k], params, retain_graph=(idx_k < len(COMP_NAMES) - 1))
                flat = torch.cat([g.detach().reshape(-1) for g in gs]) / float(N_VAL_BATCHES)
                ho_grads[k] = flat if ho_grads[k] is None else (ho_grads[k] + flat)

        objectives = {
            "Native_only": {"native": 1.0},
            "Existing_ArmB": {"native": 1.0, "position": W_POSITION, "disp_pooled": W_DISPLACEMENT},
            "Emp_Calib_Pooled": {"native": 1.0, "position": cal["w_pos_rms"], "disp_pooled": cal["w_disp_pooled_rms"]},
            "Phase_Sep": {"native": 1.0, "position": cal["w_pos_rms"], "interior": cal["w_int_rms"], "boundary": cal["w_bnd_rms"]},
            "Phase_Sep_NoPos": {"native": 1.0, "interior": cal["w_int_rms"], "boundary": cal["w_bnd_rms"]},
            "Offline_Candidate": {"native": 1.0, "position": 0.25290, "interior": 0.40032, "boundary": 0.00487},
        }

        base_eval = eval_physical_metrics_on_batches(ae, val_batches, bwdr_norm, device)
        obj_out = {}

        for obj_name, weights in objectives.items():
            g_obj = sum(w * ho_grads[k] for k, w in weights.items())
            u_dir = -g_obj / torch.linalg.norm(g_obj).clamp(min=1e-12)  # unit descent direction

            # First-order directional derivatives: <grad L_k, u_dir>
            dir_derivs = {k: float(torch.dot(ho_grads[k], u_dir).item()) for k in COMP_NAMES}

            eps_records = {}
            for eps in (1e-4, 5e-4, 2e-3):
                # Apply temporary perturbation
                offset = 0
                with torch.no_grad():
                    for p in params:
                        numel = p.numel()
                        p.add_(eps * u_dir[offset : offset + numel].reshape(p.shape))
                        offset += numel

                pert_eval = eval_physical_metrics_on_batches(ae, val_batches, bwdr_norm, device)
                actual_slopes = {
                    k: float((pert_eval["losses"][k] - base_eval["losses"][k]) / eps) for k in COMP_NAMES
                }
                phys_deltas = {
                    m: float(pert_eval[m] - base_eval[m])
                    for m in (
                        "foot_vel_int_rmse_m_s", "foot_vel_bnd_rmse_m_s", "root_rel_pos_rmse_m",
                        "root_vel_rmse_m_s", "root_xz_err_m", "root_heading_rmse_rad",
                        "sticking_speed_cm_s", "swing_foot_speed_m_s", "whole_body_speed_m_s",
                    )
                }
                eps_records[str(eps)] = {
                    "actual_loss_slopes": actual_slopes,
                    "phys_deltas": phys_deltas,
                }

                # Restore exact original parameters and verify bit-for-bit restoration
                with torch.no_grad():
                    for n, p in ae.named_parameters():
                        p.copy_(orig_state[n])
                max_restore_err = max(float((p - orig_state[n]).abs().max().item()) for n, p in ae.named_parameters())
                assert max_restore_err == 0.0, f"Restoration failed: {max_restore_err}"

            obj_out[obj_name] = {
                "weights": weights,
                "grad_norm": float(torch.linalg.norm(g_obj).item()),
                "first_order_dir_derivs": dir_derivs,
                "perturbations": eps_records,
            }

        perturbation_results[key] = {
            "baseline_heldout": base_eval,
            "optimizer_state_note": "Saved checkpoints do not include AdamW m/v moments; update geometry uses exact raw parameter gradients and equal-norm perturbations.",
            "objectives": obj_out,
        }

    # Save CSVs & JSON
    with (OUT_DIR / "gradient_norms_by_checkpoint.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    with (OUT_DIR / "empirical_coefficients.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(calib_rows[0].keys()))
        w.writeheader()
        w.writerows(calib_rows)

    full_json = {
        "comp_names": COMP_NAMES,
        "checkpoints": all_ckpt_stats,
        "update_geometry_and_perturbations": perturbation_results,
    }
    (OUT_DIR / "gradient_calibration_results.json").write_text(json.dumps(full_json, indent=2) + "\n")

    # Plot summary figure: (1) Output-space vs Param-space ratios, (2) Cosine heatmap (B 10k), (3) 5e-4 Perturbation deltas (B 10k)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    ax = axes[0]
    b10 = all_ckpt_stats["B_posvel_bwdr_step10000"]
    x_i = np.arange(len(COMP_NAMES))
    out_r = [b10["out_rms"][k] / b10["out_rms"]["native"] for k in COMP_NAMES]
    par_r = [b10["param_rms"][k] / b10["param_rms"]["native"] for k in COMP_NAMES]
    ax.bar(x_i - 0.18, out_r, width=0.35, label="Output space", color="#dd8452")
    ax.bar(x_i + 0.18, par_r, width=0.35, label="Parameter space", color="#4c72b0")
    ax.set_yscale("log")
    ax.set_xticks(x_i)
    ax.set_xticklabels(["Nat", "Pos", "Disp", "Int", "Bnd"])
    ax.set_ylabel("RMS Ratio to Native (log)")
    ax.set_title("AE Jacobian Effect (Arm B 10k)")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()

    ax = axes[1]
    cmat = np.array(b10["param_cosine_matrix"])
    im = ax.imshow(cmat, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(x_i)
    ax.set_yticks(x_i)
    ax.set_xticklabels(["Nat", "Pos", "Disp", "Int", "Bnd"])
    ax.set_yticklabels(["Nat", "Pos", "Disp", "Int", "Bnd"])
    for r in range(5):
        for c in range(5):
            ax.text(c, r, f"{cmat[r, c]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Param Gradient Cosines (Arm B 10k)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[2]
    objs_p = ["Native_only", "Existing_ArmB", "Emp_Calib_Pooled", "Phase_Sep", "Phase_Sep_NoPos", "Offline_Candidate"]
    p_res = perturbation_results["B_posvel_bwdr_step10000"]["objectives"]
    d_int = [p_res[o]["perturbations"]["0.0005"]["phys_deltas"]["foot_vel_int_rmse_m_s"] * 1000.0 for o in objs_p]
    d_bnd = [p_res[o]["perturbations"]["0.0005"]["phys_deltas"]["foot_vel_bnd_rmse_m_s"] * 1000.0 for o in objs_p]
    xo = np.arange(len(objs_p))
    ax.bar(xo - 0.18, d_int, width=0.35, label="Δ Interior Foot Vel (mm/s)", color="#2ca02c")
    ax.bar(xo + 0.18, d_bnd, width=0.35, label="Δ Boundary Foot Vel (mm/s)", color="#d62728")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(xo)
    ax.set_xticklabels(["Nat", "ArmB", "EmpPool", "PhSep", "PhNoPos", "OffCand"], rotation=20, fontsize=8)
    ax.set_ylabel("Δ RMSE at ε=5e-4 (mm/s)")
    ax.set_title("Equal-Norm Perturbation Effect (Arm B 10k)")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "gradient_calibration_summary.png", dpi=160)
    plt.close(fig)
    print("\n=== GRADIENT CALIBRATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
