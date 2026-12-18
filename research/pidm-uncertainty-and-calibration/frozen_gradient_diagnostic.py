"""Task 2: Frozen-checkpoint gradient diagnostic across Objectives A, B, B_recal, C, D."""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "transfer", ROOT / "research/physical-likelihood-transfer/run_transfer_diagnostic.py"
)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.geometry import foot_frame, support_point_positions
from models.foot_contact.semantics import STICK, SLIDE, FREE, classify_contact_transitions, support_indices
from train_physmard import load_generator
from utils.motion_process import recover_from_ric, recover_root_rot_pos

DIAG_DIR = Path(__file__).resolve().parent
CV_PARAMS_JSON = DIAG_DIR / "results/cv/cv_fitted_params.json"
OUT_DIR = DIAG_DIR / "results/gradients"
TIMESTEPS = [0, 4, 9, 19, 29, 39, 49]
FPS = 20.0
BOOTSTRAP_RESAMPLES = 4000
SEED = 20261218


def bootstrap_ci(values, rng, n_boot=BOOTSTRAP_RESAMPLES):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    if len(values) == 1:
        v = float(values[0])
        return {"mean": v, "ci_low": v, "ci_high": v, "n": 1}
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(values.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(len(values))}


def flat_grad(grads):
    return torch.cat([g.reshape(-1).float() for g in grads])


def compute_residuals_from_motion(pred_motion_train, tm, ts, ge, st, lens, air_mean):
    """Differentiable extraction of height, pitch_res, vel_xz, and diagnostic metrics."""
    b, f, _ = pred_motion_train.shape
    device = pred_motion_train.device
    phys = pred_motion_train.float() * ts[None, None, :] + tm[None, None, :]
    _, r_pos = recover_root_rot_pos(phys)
    joints = recover_from_ric(phys, 22)
    rel_joints = joints[:, :, 1:, :] - joints[:, :, 0:1, :]

    valid = torch.arange(f, device=device)[None, None, :] < lens[:, None, None]
    a = torch.stack((joints[:, :, 7], joints[:, :, 8]), dim=1)
    toe = torch.stack((joints[:, :, 10], joints[:, :, 11]), dim=1)
    a_safe = torch.where(valid[..., None], a, torch.zeros_like(a))
    u = torch.zeros_like(a)
    u[..., 0] = 1.0
    toe_safe = torch.where(valid[..., None], toe, a_safe + u)

    pts = support_point_positions(
        a_safe.reshape(b * 2, f, 3), toe_safe.reshape(b * 2, f, 3), ge.reshape(b * 2, 6)
    ).reshape(b, 2, f, 3, 3)
    idx = support_indices(st[:, :, :f])
    chosen = pts.gather(3, idx[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
    height = chosen[..., 1] - torch.where(st[:, :, :f] == 0, air_mean, 0.0)

    _, _, _, pitch = foot_frame(a_safe.reshape(b * 2, f, 3), toe_safe.reshape(b * 2, f, 3))
    pitch = pitch.reshape(b, 2, f)
    from models.foot_contact.geometry import flat_ankle_to_toe_angle
    flat = flat_ankle_to_toe_angle(ge.reshape(b * 2, 6)).reshape(b, 2)
    fm = (st[:, :, :f] == 1) | (st[:, :, :f] == 2)
    # Use pitch directly (pm cancels in affine/bias if constant, or subtract flat for flat states)
    pitch_res = torch.where(fm, pitch - flat[:, :, None], pitch)

    vel = torch.zeros((b, 2, f, 2), device=device)
    classes = torch.full((b, 2, f), -1, device=device, dtype=torch.long)
    if f > 1:
        ci = support_indices(st[:, :, 1:f])
        cur = pts[:, :, 1:].gather(3, ci[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
        prev = pts[:, :, :-1].gather(3, ci[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
        step = (torch.arange(1, f, device=device)[None, None, :] < lens[:, None, None])
        vel[:, :, 1:] = (cur[..., (0, 2)] - prev[..., (0, 2)]) * FPS * step[..., None]
        classes[:, :, 1:] = classify_contact_transitions(st[:, :, : f - 1], st[:, :, 1:f])

    # Diagnostic motion metrics (mean across valid frames in batch)
    v_step = (torch.arange(1, f, device=device)[None, :] < lens[:, None]).float()
    root_v = (r_pos[:, 1:, (0, 2)] - r_pos[:, :-1, (0, 2)]) * FPS
    root_speed_sq = (root_v.square().sum(-1) * v_step).sum() / v_step.sum().clamp(min=1.0)

    wb_v = (rel_joints[:, 1:] - rel_joints[:, :-1]) * FPS
    wb_speed_sq = (wb_v.square().mean(-1).mean(-1) * v_step).sum() / v_step.sum().clamp(min=1.0)

    # Relative foot velocity (ankle XZ minus root XZ)
    ank_v = (a_safe[:, :, 1:, (0, 2)] - a_safe[:, :, :-1, (0, 2)]) * FPS
    rel_foot_v = ank_v - root_v[:, None, :, :]
    v_step_f = v_step[:, None, :].expand(b, 2, f - 1)
    rel_foot_speed_sq = (rel_foot_v.square().sum(-1) * v_step_f).sum() / v_step_f.sum().clamp(min=1.0)

    stick_mask = (classes[:, :, 1:] == STICK) & (v_step_f > 0.5)
    stick_speed_sq = (
        vel[:, :, 1:].square().sum(-1)[stick_mask].mean()
        if stick_mask.any()
        else vel.sum() * 0.0
    )

    return {
        "phys": phys,
        "height": height,
        "pitch_res": pitch_res,
        "vel": vel,
        "classes": classes,
        "valid": valid,
        "stick_mask": stick_mask,
        "root_speed_sq": root_speed_sq,
        "wb_speed_sq": wb_speed_sq,
        "rel_foot_speed_sq": rel_foot_speed_sq,
        "stick_speed_sq": stick_speed_sq,
    }


def objective_loss(obj_name, res_dict, st, lens, fold_params_list, scales, sigma_t_val, c_orig, c_recal, t, device):
    """Compute scalar physics NLL (mean over sequences) + per-residual terms for Objective A/B/B_recal/C/D."""
    h, p, v = res_dict["height"], res_dict["pitch_res"], res_dict["vel"]
    cl, valid = res_dict["classes"], res_dict["valid"]
    b, _, f = h.shape
    v_step = (torch.arange(1, f, device=device)[None, None, :] < lens[:, None, None])

    h_loss_seq = torch.zeros(b, device=device)
    p_loss_seq = torch.zeros(b, device=device)
    v_loss_seq = torch.zeros(b, device=device)

    for bi in range(b):
        fp = fold_params_list[bi]["residuals"]
        air = (st[bi, :, :f] == 0) & valid[bi]
        con = (st[bi, :, :f] > 0) & valid[bi]
        flt = ((st[bi, :, :f] == 1) | (st[bi, :, :f] == 2)) & valid[bi]
        oth = (~((st[bi, :, :f] == 1) | (st[bi, :, :f] == 2))) & valid[bi]

        def gauss_1d(vals, mask, rname, scale_sd):
            if not mask.any():
                return vals.sum() * 0.0
            x = vals[mask]
            s2 = scale_sd * scale_sd
            rp = fp[rname][str(t)]
            if obj_name == "A_fixed_S":
                m, var = 0.0, s2
            elif obj_name == "B_pdf_orig":
                m, var = 0.0, s2 * (sigma_t_val / c_orig)
            elif obj_name == "B_pdf_recal":
                m, var = 0.0, s2 * (sigma_t_val / c_recal)
            elif obj_name in ("C_add_cent_iso", "C_add_cent_full"):
                m, var = 0.0, s2 + rp["v_cent"][0][0]
            elif obj_name == "D_affine":
                a0 = rp["a"][0]
                w0 = rp["W"][0][0]
                # Maximize log p(R_rec | R_hat): NLL wrt R_hat via m_pred = a + W * x => R_rec - (a + W * x)
                # Here in training proxy R_rec=0 target: NLL(a + W*x, S + V_cond)
                # Wait: in physics NLL evaluated on R_hat, the affine objective targets R_target = 0 under m = a + W*x:
                # 0.5 * ((0 - (a + W*x))^2 / (S + V_cond)) = 0.5 * ((a + W*x)^2 / (S + V_cond))
                var = s2 + rp["v_cond"][0][0]
                return (0.5 * ((a0 + w0 * x).square() / var + math.log(2 * math.pi * var))).sum()
            else:
                raise ValueError(obj_name)
            return (0.5 * ((x - m).square() / var + math.log(2 * math.pi * var))).sum()

        def gauss_2d(vals, mask, rname, scale_sd):
            if not mask.any():
                return vals.sum() * 0.0
            x = vals[mask]  # [N, 2]
            s2 = scale_sd * scale_sd
            rp = fp[rname][str(t)]
            if obj_name == "A_fixed_S":
                var = s2
                return (0.5 * ((x.square().sum(-1)) / var + 2 * math.log(2 * math.pi * var))).sum()
            elif obj_name == "B_pdf_orig":
                var = s2 * (sigma_t_val / c_orig)
                return (0.5 * ((x.square().sum(-1)) / var + 2 * math.log(2 * math.pi * var))).sum()
            elif obj_name == "B_pdf_recal":
                var = s2 * (sigma_t_val / c_recal)
                return (0.5 * ((x.square().sum(-1)) / var + 2 * math.log(2 * math.pi * var))).sum()
            elif obj_name == "C_add_cent_iso":
                vc = 0.5 * (rp["v_cent"][0][0] + rp["v_cent"][1][1])
                var = s2 + vc
                return (0.5 * ((x.square().sum(-1)) / var + 2 * math.log(2 * math.pi * var))).sum()
            elif obj_name == "C_add_cent_full":
                cov = torch.tensor(rp["v_cent"], device=device, dtype=torch.float32) + s2 * torch.eye(2, device=device)
                inv_c = torch.linalg.inv(cov)
                ld = torch.logdet(cov)
                quad = torch.einsum("ni,ij,nj->n", x, inv_c, x)
                return (0.5 * (quad + ld + 2 * math.log(2 * math.pi))).sum()
            elif obj_name == "D_affine":
                a_v = torch.tensor(rp["a"], device=device, dtype=torch.float32)
                W_v = torch.tensor(rp["W"], device=device, dtype=torch.float32)
                cov = torch.tensor(rp["v_cond"], device=device, dtype=torch.float32) + s2 * torch.eye(2, device=device)
                inv_c = torch.linalg.inv(cov)
                ld = torch.logdet(cov)
                pred_m = a_v[None, :] + x @ W_v.T
                quad = torch.einsum("ni,ij,nj->n", pred_m, inv_c, pred_m)
                return (0.5 * (quad + ld + 2 * math.log(2 * math.pi))).sum()
            else:
                raise ValueError(obj_name)

        h_loss_seq[bi] = gauss_1d(h[bi], air, "height_air", scales["height_air"]) + gauss_1d(h[bi], con, "height_contact", scales["height_contact"])
        # Note: for other_pitch, subtract other_pitch_mean? In affine/bias it's absorbed; keep consistent with PhysMARD:
        p_loss_seq[bi] = gauss_1d(p[bi], flt, "pitch_flat", scales["pitch_flat"]) + gauss_1d(p[bi], oth, "pitch_other", scales["pitch_other"])
        v_loss_seq[bi] = (
            gauss_2d(v[bi, :, 1:], (cl[bi, :, 1:] == STICK) & v_step[bi], "vel_sticking", scales["vel_sticking"])
            + gauss_2d(v[bi, :, 1:], (cl[bi, :, 1:] == SLIDE) & v_step[bi], "vel_sliding", scales["vel_sliding"])
            + gauss_2d(v[bi, :, 1:], (cl[bi, :, 1:] == FREE) & v_step[bi], "vel_free", scales["vel_free"])
        )

    h_mean, p_mean, v_mean = h_loss_seq.mean(), p_loss_seq.mean(), v_loss_seq.mean()
    return h_mean + p_mean + v_mean, h_mean, p_mean, v_mean


def run_checkpoint(ckpt_name, ckpt_path, cv_params, device, rng):
    panel = json.loads(T.PANEL.read_text())["items"]
    rows = T.select_panel(panel)
    ref = np.load(T.REF, allow_pickle=False)["normalized_motions"].astype(np.float32)
    em = torch.as_tensor(np.load(T.EM).astype(np.float32), device=device)
    es = torch.as_tensor(np.load(T.ES).astype(np.float32), device=device)
    tm = torch.as_tensor(np.load(T.DATA / "Mean.npy").astype(np.float32), device=device)
    ts = torch.as_tensor(np.load(T.DATA / "Std.npy").astype(np.float32), device=device)

    gm = json.loads(T.GMAN.read_text())
    p0_path = Path(gm["generator_checkpoint"])
    old_j3 = Path(gm["j3_checkpoint"])
    p3_path = Path(gm["corrected_p3_checkpoint"])
    ae_path = Path(gm["autoencoder"])

    posterior, _, _ = T.load_posterior(old_j3, p3_path, device)
    cal_dict = T.scales(posterior)
    air_mean = float(cal_dict["air_height_mean"])
    other_pitch_mean = float(cal_dict["other_pitch_mean"])

    m = physmard_manuscript(
        ae_dim=512, cond_mode="text", prediction="xstart", use_kl=False,
        contact_conditioning=True, contact_attention_mode="aligned_local",
    ).to(device)
    p0_meta = load_generator(m, T.BASE, p0_path, "ema")
    if ckpt_path is not None:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["ema_trainable"], strict=False)
        del ck

    names = set(p0_meta["metadata"]["trainable_names"])
    for n, v in m.named_parameters():
        v.requires_grad_(n in names)
    m.train()  # Match stage2_calibration.py production training mode
    params = [v for v in m.parameters() if v.requires_grad]

    ae = AE_models["AE_Model"](input_width=67).to(device).eval().requires_grad_(False)
    ae.load_state_dict(torch.load(ae_path, map_location="cpu", weights_only=False)["ae"])

    conds = T.sample_conditions(rows, ref, posterior, m, em, es, device)
    groups = {}
    for r in rows:
        groups.setdefault(int(r["panel_index"]) // 8, []).append(r)

    scales = cv_params["scales"]
    c_orig = cv_params["c_orig"]
    c_recal = cv_params["c_recal"]
    sigma_t_map = {int(k): float(v) for k, v in cv_params["sigma_t"].items()}
    p2f = cv_params[ckpt_name]["panel_to_fold"]
    folds_list = cv_params[ckpt_name]["folds"]

    objectives = ["A_fixed_S", "B_pdf_orig", "B_pdf_recal", "C_add_cent_iso", "C_add_cent_full", "D_affine"]
    records = {obj: {t: [] for t in TIMESTEPS} for obj in objectives}

    for gi, rs0 in sorted(groups.items()):
        rs = sorted(rs0, key=lambda r: len(r["tokens"]) + 2, reverse=True)
        ids = [int(r["panel_index"]) for r in rs]
        lens = torch.tensor([int(r["frames"]) for r in rs], device=device)
        tok_lens = lens // 4
        captions = [r["caption"] for r in rs]
        fold_params_batch = [folds_list[p2f[str(pidx)]] for pidx in ids]

        x_rec_train = T.eval_to_train(torch.as_tensor(ref[ids], device=device), em, es, tm, ts)
        x_rec_phys = x_rec_train * ts[None, None] + tm[None, None]
        with torch.no_grad():
            z0 = ae.encode(x_rec_train)
            ge, st = T.stack_condition(ids, conds, "teacher")
        clean_seq = z0.permute(0, 2, 1)

        seed = int(panel[gi * 8]["paired_generation_seed"])
        gen = torch.Generator(device=device).manual_seed(seed + 41017)
        noise = torch.randn((len(rs), 49, 512), generator=gen, device=device)

        # Compute A_VLB gradient once per group (matching mixed-t training convention)
        T.seed_all(seed + 2000)
        _, _, A_vlb, _ = m.forward_loss(z0, captions, tok_lens, decoder=None, geometry=ge, contact_states=st, return_terms=True)
        g_A = flat_grad(torch.autograd.grad(A_vlb, params))
        norm_A = float(g_A.norm().item())

        for t in TIMESTEPS:
            seq_t = torch.full((len(rs),), int(t), device=device, dtype=torch.long)
            T.seed_all(seed + 53001)
            indices, noisy, token_t, token_cond = m.full_mask_probe(clean_seq, captions, tok_lens, seq_t, ge, st, noise=noise)
            est_tokens = m.DiffMLPs.ddim_x0(noisy, token_t, token_cond, reduced_steps=m.physics_ddim_steps)
            pred_seq = clean_seq.reshape(len(rs) * 49, 512).index_copy(0, indices, est_tokens).reshape(len(rs), 49, 512)
            z0_hat = pred_seq.permute(0, 2, 1)
            x_hat_train = m.decoder_time_major(ae.decode_for_valid_lengths(z0_hat, tok_lens))

            rd = compute_residuals_from_motion(x_hat_train, tm, ts, ge, st, lens, air_mean)
            # Subtract other_pitch_mean on non-flat states to match residual convention
            f_max = rd["pitch_res"].shape[-1]
            fm = (st[:, :, :f_max] == 1) | (st[:, :, :f_max] == 2)
            rd["pitch_res"] = torch.where(fm, rd["pitch_res"], rd["pitch_res"] - other_pitch_mean)

            # Reconstruction MSE vs recorded motion on valid frames
            v_frame_m = (torch.arange(f_max, device=device)[None, :] < lens[:, None]).float()
            recon_mse = ((rd["phys"] - x_rec_phys[:, :f_max]).square().mean(-1) * v_frame_m).sum() / v_frame_m.sum().clamp(min=1.0)

            # Stick err MSE vs recorded sticking velocity
            with torch.no_grad():
                j_rec = recover_from_ric(x_rec_phys[:, :f_max], 22)
                a_r = torch.stack((j_rec[:, :, 7], j_rec[:, :, 8]), dim=1)
                t_r = torch.stack((j_rec[:, :, 10], j_rec[:, :, 11]), dim=1)
                pts_r = support_point_positions(a_r.reshape(len(rs) * 2, f_max, 3), t_r.reshape(len(rs) * 2, f_max, 3), ge.reshape(len(rs) * 2, 6)).reshape(len(rs), 2, f_max, 3, 3)
                ci_r = support_indices(st[:, :, 1:f_max])
                vel_rec = (pts_r[:, :, 1:].gather(3, ci_r[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)[..., (0, 2)] - pts_r[:, :, :-1].gather(3, ci_r[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)[..., (0, 2)]) * FPS
            stick_err_mse = (
                (rd["vel"][:, :, 1:] - vel_rec).square().sum(-1)[rd["stick_mask"]].mean()
                if rd["stick_mask"].any()
                else rd["vel"].sum() * 0.0
            )

            # Metric gradients w.r.t. theta (computed once per group, t)
            metric_tensors = {
                "stick_err_mse": stick_err_mse,
                "stick_speed_sq": rd["stick_speed_sq"],
                "root_speed_sq": rd["root_speed_sq"],
                "rel_foot_speed_sq": rd["rel_foot_speed_sq"],
                "wb_speed_sq": rd["wb_speed_sq"],
                "recon_mse": recon_mse,
            }
            metric_grads = {}
            for mname, mtens in metric_tensors.items():
                if mtens.requires_grad:
                    metric_grads[mname] = flat_grad(torch.autograd.grad(mtens, params, retain_graph=True, allow_unused=True))
                else:
                    metric_grads[mname] = torch.zeros_like(g_A)

            # Evaluate each objective
            for obj_idx, obj in enumerate(objectives):
                retain = obj_idx < len(objectives) - 1
                loss_tot, l_h, l_p, l_v = objective_loss(
                    obj, rd, st, lens, fold_params_batch, scales, sigma_t_map[t], c_orig, c_recal, t, device
                )
                grads_all = torch.autograd.grad(
                    loss_tot, [rd["height"], rd["pitch_res"], rd["vel"], x_hat_train, z0_hat] + params, retain_graph=True
                )
                gh, gp, gv, gx, gz = grads_all[:5]
                g_th = flat_grad(grads_all[5:])
                norm_th = float(g_th.norm().item())
                cos_A = float(torch.nn.functional.cosine_similarity(g_th, g_A, dim=0).item()) if norm_th > 0 and norm_A > 0 else 0.0

                # Per-residual theta norms
                g_th_h = flat_grad(torch.autograd.grad(l_h, params, retain_graph=True))
                g_th_p = flat_grad(torch.autograd.grad(l_p, params, retain_graph=True))
                g_th_v = flat_grad(torch.autograd.grad(l_v, params, retain_graph=retain or (obj_idx < len(objectives) - 1)))

                # Directional derivatives under raw (-g_th) and unit (-g_th / ||g_th||) descent
                dir_raw, dir_unit = {}, {}
                for mname, gm_vec in metric_grads.items():
                    dot = float(torch.dot(gm_vec, -g_th).item())
                    dir_raw[mname] = dot
                    dir_unit[mname] = dot / norm_th if norm_th > 0 else 0.0

                records[obj][t].append({
                    "group": gi,
                    "norm_dR_height": float(gh.norm().item()),
                    "norm_dR_pitch": float(gp.norm().item()),
                    "norm_dR_vel": float(gv.norm().item()),
                    "norm_dx": float(gx.norm().item()),
                    "norm_dz0": float(gz.norm().item()),
                    "norm_dtheta": norm_th,
                    "norm_A_vlb": norm_A,
                    "ratio_B_A": norm_th / norm_A if norm_A > 0 else 0.0,
                    "cosine_A": cos_A,
                    "norm_theta_height": float(g_th_h.norm().item()),
                    "norm_theta_pitch": float(g_th_p.norm().item()),
                    "norm_theta_vel": float(g_th_v.norm().item()),
                    "dir_raw": dir_raw,
                    "dir_unit": dir_unit,
                })
        print(f"[{ckpt_name}] completed group {gi}", flush=True)

    # Summarize per (objective, timestep) and across timesteps
    summary = {}
    for obj in objectives:
        summary[obj] = {"by_timestep": {}, "timestep_concentration": {}}
        tot_norm_sum = 0.0
        t_means = {}
        for t in TIMESTEPS:
            recs = records[obj][t]
            keys = ("norm_dR_height", "norm_dR_pitch", "norm_dR_vel", "norm_dx", "norm_dz0", "norm_dtheta", "norm_A_vlb", "ratio_B_A", "cosine_A", "norm_theta_height", "norm_theta_pitch", "norm_theta_vel")
            st_t = {k: bootstrap_ci([r[k] for r in recs], rng) for k in keys}
            st_t["dir_raw"] = {m: bootstrap_ci([r["dir_raw"][m] for r in recs], rng) for m in recs[0]["dir_raw"]}
            st_t["dir_unit"] = {m: bootstrap_ci([r["dir_unit"][m] for r in recs], rng) for m in recs[0]["dir_unit"]}
            summary[obj]["by_timestep"][str(t)] = st_t
            t_means[t] = st_t["norm_dtheta"]["mean"]
            tot_norm_sum += t_means[t]
        for t in TIMESTEPS:
            summary[obj]["timestep_concentration"][str(t)] = t_means[t] / max(tot_norm_sum, 1e-12)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    device = torch.device(args.device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    cv_params = json.loads(CV_PARAMS_JSON.read_text())
    gm = json.loads(T.GMAN.read_text())

    res = {
        "P0": run_checkpoint("P0", None, cv_params, device, rng),
        "Constant_J3": run_checkpoint("Constant_J3", Path(gm["j3_checkpoint"]), cv_params, device, rng),
    }
    out_file = OUT_DIR / "frozen_gradient_results.json"
    out_file.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
