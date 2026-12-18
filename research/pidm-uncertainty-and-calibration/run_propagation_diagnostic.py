"""Successive-stage uncertainty propagation diagnostic (Stage A -> B -> C -> D) for P0."""
import importlib.util
import json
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

OUT_DIR = Path(__file__).resolve().parent / "results"
STAGE1_JSON = Path(__file__).resolve().parent / "results/stage1_uncertainty.json"
VAR_SCHED_JSON = ROOT / "research/pidm-timestep-recovery/results/variance_schedule.json"
TIMESTEPS = [0, 4, 9, 19, 29, 39, 49]
REF_T = 9
FPS = 20.0
BOOTSTRAP_RESAMPLES = 4000
BOOTSTRAP_SEED = 20261218


def bootstrap_ci(values, rng, n_boot=BOOTSTRAP_RESAMPLES):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n_motions": 0}
    if len(values) == 1:
        v = float(values[0])
        return {"mean": v, "ci_low": v, "ci_high": v, "n_motions": 1}
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(values.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_motions": int(len(values)),
    }


def wrap_angle_rad(delta):
    return (delta + np.pi) % (2.0 * np.pi) - np.pi


def summarize_error_list(err_list, mid_list, rng):
    """Compute pooled & motion-level stats from per-record arrays; verify MSE == var + bias^2."""
    if not err_list:
        return {"n_obs": 0, "n_motions": 0}
    err = np.concatenate([np.asarray(e, dtype=np.float64).reshape(-1) for e in err_list])
    mids = np.concatenate([np.full(np.asarray(e).size, m, dtype=np.int32) for e, m in zip(err_list, mid_list)])
    if len(err) == 0:
        return {"n_obs": 0, "n_motions": 0}

    bias = float(err.mean())
    var = float(err.var(ddof=0))
    mse = float(np.mean(err * err))
    rmse = float(np.sqrt(mse))
    diff = abs(mse - (var + bias * bias))
    if diff > 1e-10:
        raise AssertionError(f"MSE != var + bias^2: diff={diff}")

    unique_m = np.unique(mids)
    m_bias, m_var, m_mse, m_rmse = [], [], [], []
    for m in unique_m:
        em = err[mids == m]
        m_bias.append(float(em.mean()))
        m_var.append(float(em.var(ddof=0)))
        mm = float(np.mean(em * em))
        m_mse.append(mm)
        m_rmse.append(float(np.sqrt(mm)))

    return {
        "n_obs": int(len(err)),
        "n_motions": int(len(unique_m)),
        "pooled": {
            "bias": bias,
            "variance": var,
            "mse": mse,
            "rmse": rmse,
            "mse_minus_var_plus_bias2": float(diff),
        },
        "motion_level": {
            "bias": bootstrap_ci(m_bias, rng),
            "variance": bootstrap_ci(m_var, rng),
            "mse": bootstrap_ci(m_mse, rng),
            "rmse": bootstrap_ci(m_rmse, rng),
        },
    }


def summarize_temporal_pos_cov(p_cur_list, p_prev_list, v_err_list, rng):
    """Analyze Var(e_v) = FPS^2 * (Var(e_p_cur) + Var(e_p_prev) - 2 Cov(e_p_cur, e_p_prev))."""
    if not p_cur_list:
        return {"n_obs": 0}
    ep_c = np.concatenate([np.asarray(x, dtype=np.float64).reshape(-1) for x in p_cur_list])
    ep_p = np.concatenate([np.asarray(x, dtype=np.float64).reshape(-1) for x in p_prev_list])
    ev = np.concatenate([np.asarray(x, dtype=np.float64).reshape(-1) for x in v_err_list])
    if len(ep_c) == 0:
        return {"n_obs": 0}

    var_c = float(ep_c.var(ddof=0))
    var_p = float(ep_p.var(ddof=0))
    cov_cp = float(np.mean((ep_c - ep_c.mean()) * (ep_p - ep_p.mean())))
    corr_cp = float(cov_cp / np.sqrt(var_c * var_p)) if (var_c > 0 and var_p > 0) else 0.0
    var_v = float(ev.var(ddof=0))
    var_v_from_pos = (FPS * FPS) * (var_c + var_p - 2.0 * cov_cp)
    rel_err = abs(var_v - var_v_from_pos) / max(var_v, 1e-12)
    return {
        "n_component_obs": int(len(ep_c)),
        "var_pos_cur_m2": var_c,
        "var_pos_prev_m2": var_p,
        "cov_pos_cur_prev_m2": cov_cp,
        "corr_pos_cur_prev": corr_cp,
        "var_vel_m2_s2": var_v,
        "var_vel_from_pos_cov_m2_s2": float(var_v_from_pos),
        "identity_rel_err": float(rel_err),
        "uncorrelated_ratio_var_v_over_2fps2_var_p": float(
            var_v / max((FPS * FPS) * (var_c + var_p), 1e-12)
        ),
    }


def extract_kinematics(phys_motion, ge, st, n_frames, device):
    """Compute Stage C kinematics and Stage D physical observations for [1, F, 67]."""
    lens = torch.tensor([n_frames], device=device, dtype=torch.long)
    r_quat, r_pos = recover_root_rot_pos(phys_motion)
    yaw = 2.0 * torch.atan2(r_quat[..., 2], r_quat[..., 0])
    joints = recover_from_ric(phys_motion, 22)
    rel_joints = joints[:, :, 1:, :] - joints[:, :, 0:1, :]

    a = torch.stack((joints[:, :, 7], joints[:, :, 8]), dim=1)
    toe = torch.stack((joints[:, :, 10], joints[:, :, 11]), dim=1)
    pts = support_point_positions(
        a.reshape(2, n_frames, 3), toe.reshape(2, n_frames, 3), ge.reshape(2, 6)
    ).reshape(1, 2, n_frames, 3, 3)

    idx = support_indices(st[:, :, :n_frames])
    chosen = pts.gather(3, idx[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
    height = chosen[..., 1]
    _, _, _, pitch = foot_frame(a.reshape(2, n_frames, 3), toe.reshape(2, n_frames, 3))
    pitch = pitch.reshape(1, 2, n_frames)

    vel = torch.zeros((1, 2, n_frames, 2), device=device)
    classes = torch.full((1, 2, n_frames), -1, device=device, dtype=torch.long)
    if n_frames > 1:
        ci = support_indices(st[:, :, 1:n_frames])
        cur = pts[:, :, 1:].gather(3, ci[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
        prev = pts[:, :, :-1].gather(3, ci[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
        vel[:, :, 1:] = (cur[..., (0, 2)] - prev[..., (0, 2)]) * FPS
        classes[:, :, 1:] = classify_contact_transitions(
            st[:, :, : n_frames - 1], st[:, :, 1:n_frames]
        )

    return {
        "root_pos": r_pos[0, :n_frames].cpu().numpy(),
        "root_yaw": yaw[0, :n_frames].cpu().numpy(),
        "rel_joints": rel_joints[0, :n_frames].cpu().numpy(),
        "world_joints": joints[0, :n_frames].cpu().numpy(),
        "support_pts_all": pts[0, :, :n_frames].cpu().numpy(),
        "support_pos": chosen[0, :, :n_frames].cpu().numpy(),
        "height_m": height[0, :, :n_frames].cpu().numpy(),
        "pitch_rad": pitch[0, :, :n_frames].cpu().numpy(),
        "velocity_xz_m_s": vel[0, :, :n_frames].cpu().numpy(),
        "classes": classes[0, :, :n_frames].cpu().numpy(),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(device)

    panel = json.loads(T.PANEL.read_text())["items"]
    rows = T.select_panel(panel)
    rz = np.load(T.REF, allow_pickle=False)
    ref = rz["normalized_motions"].astype(np.float32)

    em = torch.as_tensor(np.load(T.EM).astype(np.float32), device=device)
    es = torch.as_tensor(np.load(T.ES).astype(np.float32), device=device)
    tm = torch.as_tensor(np.load(T.DATA / "Mean.npy").astype(np.float32), device=device)
    ts = torch.as_tensor(np.load(T.DATA / "Std.npy").astype(np.float32), device=device)

    gm = json.loads(T.GMAN.read_text())
    p0_ckpt = Path(gm["generator_checkpoint"])
    old_j3 = Path(gm["j3_checkpoint"])
    p3_ckpt = Path(gm["corrected_p3_checkpoint"])
    ae_ckpt = Path(gm["autoencoder"])

    posterior, _, _ = T.load_posterior(old_j3, p3_ckpt, device)
    m = physmard_manuscript(
        ae_dim=512,
        cond_mode="text",
        prediction="xstart",
        use_kl=False,
        contact_conditioning=True,
        contact_attention_mode="aligned_local",
    ).to(device)
    load_generator(m, T.BASE, p0_ckpt, "ema")
    m.eval().requires_grad_(False)

    ae = AE_models["AE_Model"](input_width=67).to(device).eval().requires_grad_(False)
    ae.load_state_dict(torch.load(ae_ckpt, map_location="cpu", weights_only=False)["ae"])

    conds = T.sample_conditions(rows, ref, posterior, m, em, es, device)
    groups = {}
    for r in rows:
        groups.setdefault(int(r["panel_index"]) // 8, []).append(r)

    # Precompute recorded and AE-reconstructed Stage A/B/C/D per panel_index
    rec_cache = {}
    with torch.no_grad():
        for r in rows:
            pidx = int(r["panel_index"])
            n = int(r["frames"])
            assert n % 4 == 0, f"Expected frame length multiple of 4, got {n}"
            tok_n = n // 4
            x_eval = torch.as_tensor(ref[pidx : pidx + 1, :n], device=device)
            x_train = T.eval_to_train(x_eval, em, es, tm, ts)
            # Pad to max 196 for AE encode just like run_proxy
            x_pad = torch.as_tensor(ref[pidx : pidx + 1], device=device)
            x_train_pad = T.eval_to_train(x_pad, em, es, tm, ts)
            z0 = ae.encode(x_train_pad)  # [1, 512, 49]
            ae_dec_train = m.decoder_time_major(ae.decode_for_valid_lengths(z0, torch.tensor([tok_n], device=device)))
            x_rec_phys = x_train * ts[None, None] + tm[None, None]
            x_ae_phys = ae_dec_train[:, :n] * ts[None, None] + tm[None, None]

            ge = conds[pidx]["teacher_geometry"].reshape(1, 2, 6)
            st = conds[pidx]["teacher_states"]
            rec_cache[pidx] = {
                "n": n,
                "tok_n": tok_n,
                "z0": z0[0, :, :tok_n].cpu().numpy(),
                "x_rec_phys": x_rec_phys[0, :n].cpu().numpy(),
                "x_ae_phys": x_ae_phys[0, :n].cpu().numpy(),
                "kin_rec": extract_kinematics(x_rec_phys, ge, st, n, device),
                "kin_ae": extract_kinematics(x_ae_phys, ge, st, n, device),
                "states": st[0, :, :n].cpu().numpy(),
            }

    # Storage per timestep for Stage A, B, C, D
    buckets = {
        t: {
            "mids": [],
            # Stage A
            "A_z": [],
            # Stage B (vs rec, vs AE)
            "B_all_vs_rec": [], "B_all_vs_ae": [],
            "B_ric_vs_rec": [], "B_ric_vs_ae": [],
            "B_rvel_vs_rec": [], "B_rvel_vs_ae": [],
            "B_ry_vs_rec": [], "B_ry_vs_ae": [],
            # Stage C (vs rec, vs AE)
            "C_rpos_vs_rec": [], "C_rpos_vs_ae": [],
            "C_ryaw_vs_rec": [], "C_ryaw_vs_ae": [],
            "C_relj_vs_rec": [], "C_relj_vs_ae": [],
            "C_worldj_vs_rec": [], "C_worldj_vs_ae": [],
            "C_sup_vs_rec": [], "C_sup_vs_ae": [],
            # Stage D
            "D_h_air": [], "D_h_air_mids": [],
            "D_h_con": [], "D_h_con_mids": [],
            "D_p_flt": [], "D_p_flt_mids": [],
            "D_p_oth": [], "D_p_oth_mids": [],
            "D_v_stk": [], "D_v_stk_mids": [], "D_pcur_stk": [], "D_pprev_stk": [],
            "D_v_sld": [], "D_v_sld_mids": [], "D_pcur_sld": [], "D_pprev_sld": [],
            "D_v_fre": [], "D_v_fre_mids": [], "D_pcur_fre": [], "D_pprev_fre": [],
            "D_v_all": [], "D_v_all_mids": [], "D_pcur_all": [], "D_pprev_all": [],
        }
        for t in TIMESTEPS
    }

    with torch.no_grad():
        for gi, rs0 in sorted(groups.items()):
            rs = sorted(rs0, key=lambda r: len(r["tokens"]) + 2, reverse=True)
            ids = [int(r["panel_index"]) for r in rs]
            lens = torch.tensor([int(r["frames"]) for r in rs], device=device)
            tok_lens = lens // 4
            x_train_batch = T.eval_to_train(torch.as_tensor(ref[ids], device=device), em, es, tm, ts)
            z_batch = ae.encode(x_train_batch)
            clean_seq = z_batch.permute(0, 2, 1)
            ge, st = T.stack_condition(ids, conds, "teacher")

            for slot in range(2):
                seed = int(panel[gi * 8]["paired_generation_seed"]) + slot * T.SEED_STRIDE
                gen = torch.Generator(device=device).manual_seed(seed + 41017)
                noise = torch.randn((len(rs), 49, 512), generator=gen, device=device)

                for t in TIMESTEPS:
                    seq_t = torch.full((len(rs),), int(t), device=device, dtype=torch.long)
                    T.seed_all(seed + 53001)
                    indices, noisy, token_t, token_cond = m.full_mask_probe(
                        clean_seq, [r["caption"] for r in rs], tok_lens, seq_t, ge, st, noise=noise
                    )
                    est_tokens = m.DiffMLPs.ddim_x0(noisy, token_t, token_cond, reduced_steps=m.physics_ddim_steps)
                    pred_seq = clean_seq.reshape(len(rs) * 49, 512).index_copy(0, indices, est_tokens).reshape(len(rs), 49, 512)
                    z0_hat_batch = pred_seq.permute(0, 2, 1)
                    dec_train = m.decoder_time_major(ae.decode_for_valid_lengths(z0_hat_batch, tok_lens))
                    x_hat_phys_batch = dec_train * ts[None, None] + tm[None, None]

                    bk = buckets[t]
                    for bi, r in enumerate(rs):
                        pidx = int(r["panel_index"])
                        rc = rec_cache[pidx]
                        n, tok_n = rc["n"], rc["tok_n"]
                        bk["mids"].append(pidx)

                        # Stage A
                        z0_hat = z0_hat_batch[bi, :, :tok_n].cpu().numpy()
                        bk["A_z"].append(z0_hat - rc["z0"])

                        # Stage B
                        x_hat = x_hat_phys_batch[bi, :n].cpu().numpy()
                        for lbl, ref_x in (("rec", rc["x_rec_phys"]), ("ae", rc["x_ae_phys"])):
                            dx = x_hat - ref_x
                            bk[f"B_all_vs_{lbl}"].append(dx)
                            bk[f"B_ric_vs_{lbl}"].append(dx[:, 4:67])
                            bk[f"B_rvel_vs_{lbl}"].append(dx[:, 1:3] * FPS)
                            bk[f"B_ry_vs_{lbl}"].append(dx[:, 3])

                        # Stage C & D
                        kh = extract_kinematics(
                            x_hat_phys_batch[bi : bi + 1, :n],
                            ge[bi : bi + 1],
                            st[bi : bi + 1],
                            n,
                            device,
                        )
                        for lbl, kr in (("rec", rc["kin_rec"]), ("ae", rc["kin_ae"])):
                            bk[f"C_rpos_vs_{lbl}"].append(kh["root_pos"] - kr["root_pos"])
                            bk[f"C_ryaw_vs_{lbl}"].append(wrap_angle_rad(kh["root_yaw"] - kr["root_yaw"]))
                            bk[f"C_relj_vs_{lbl}"].append(kh["rel_joints"] - kr["rel_joints"])
                            bk[f"C_worldj_vs_{lbl}"].append(kh["world_joints"] - kr["world_joints"])
                            bk[f"C_sup_vs_{lbl}"].append(kh["support_pos"] - kr["support_pos"])

                        # Stage D (vs recorded)
                        kr = rc["kin_rec"]
                        cs = rc["states"]
                        air = cs == 0
                        con = cs > 0
                        flt = (cs == 1) | (cs == 2)
                        oth = ~flt
                        eh = kh["height_m"] - kr["height_m"]
                        ep = kh["pitch_rad"] - kr["pitch_rad"]
                        if air.any():
                            bk["D_h_air"].append(eh[air]); bk["D_h_air_mids"].append(pidx)
                        if con.any():
                            bk["D_h_con"].append(eh[con]); bk["D_h_con_mids"].append(pidx)
                        if flt.any():
                            bk["D_p_flt"].append(ep[flt]); bk["D_p_flt_mids"].append(pidx)
                        if oth.any():
                            bk["D_p_oth"].append(ep[oth]); bk["D_p_oth_mids"].append(pidx)

                        # Velocity + temporal covariance of support-point position errors
                        if n > 1:
                            cl = kh["classes"][:, 1:]
                            ci = support_indices(torch.as_tensor(cs[:, 1:])).numpy()
                            # Gather support point selected by ci at frames t and t-1
                            p_cur_hat = np.take_along_axis(kh["support_pts_all"][:, 1:], ci[:, :, None, None], axis=2).squeeze(2)[..., (0, 2)]
                            p_prev_hat = np.take_along_axis(kh["support_pts_all"][:, :-1], ci[:, :, None, None], axis=2).squeeze(2)[..., (0, 2)]
                            p_cur_rec = np.take_along_axis(kr["support_pts_all"][:, 1:], ci[:, :, None, None], axis=2).squeeze(2)[..., (0, 2)]
                            p_prev_rec = np.take_along_axis(kr["support_pts_all"][:, :-1], ci[:, :, None, None], axis=2).squeeze(2)[..., (0, 2)]
                            ep_cur = p_cur_hat - p_cur_rec
                            ep_prev = p_prev_hat - p_prev_rec
                            ev = kh["velocity_xz_m_s"][:, 1:] - kr["velocity_xz_m_s"][:, 1:]

                            for cname, cid in (("stk", STICK), ("sld", SLIDE), ("fre", FREE)):
                                mask = cl == cid
                                if mask.any():
                                    bk[f"D_v_{cname}"].append(ev[mask])
                                    bk[f"D_v_{cname}_mids"].append(pidx)
                                    bk[f"D_pcur_{cname}"].append(ep_cur[mask])
                                    bk[f"D_pprev_{cname}"].append(ep_prev[mask])
                            bk["D_v_all"].append(ev)
                            bk["D_v_all_mids"].append(pidx)
                            bk["D_pcur_all"].append(ep_cur)
                            bk["D_pprev_all"].append(ep_prev)
            print(f"completed group {gi}", flush=True)

    # Summarize AE reconstruction baseline (D(z0) vs recorded)
    ae_mids = [int(r["panel_index"]) for r in rows]
    ae_baseline = {
        "B_all_67": summarize_error_list([rec_cache[p]["x_ae_phys"] - rec_cache[p]["x_rec_phys"] for p in ae_mids], ae_mids, rng),
        "B_ric_xyz_m": summarize_error_list([rec_cache[p]["x_ae_phys"][:, 4:67] - rec_cache[p]["x_rec_phys"][:, 4:67] for p in ae_mids], ae_mids, rng),
        "C_world_joints_m": summarize_error_list([rec_cache[p]["kin_ae"]["world_joints"] - rec_cache[p]["kin_rec"]["world_joints"] for p in ae_mids], ae_mids, rng),
        "C_support_pos_m": summarize_error_list([rec_cache[p]["kin_ae"]["support_pos"] - rec_cache[p]["kin_rec"]["support_pos"] for p in ae_mids], ae_mids, rng),
    }

    # Summarize all timesteps
    by_t = {}
    stage1_ref = json.loads(STAGE1_JSON.read_text())["models"]["P0"]
    max_s1_var_rel_diff = 0.0
    for t in TIMESTEPS:
        bk = buckets[t]
        mids = bk["mids"]
        res_t = {
            "stage_A": {
                "latent_z0": summarize_error_list(bk["A_z"], mids, rng),
            },
            "stage_B": {
                "all_67_vs_rec": summarize_error_list(bk["B_all_vs_rec"], mids, rng),
                "all_67_vs_ae": summarize_error_list(bk["B_all_vs_ae"], mids, rng),
                "ric_xyz_m_vs_rec": summarize_error_list(bk["B_ric_vs_rec"], mids, rng),
                "ric_xyz_m_vs_ae": summarize_error_list(bk["B_ric_vs_ae"], mids, rng),
                "root_xz_vel_m_s_vs_rec": summarize_error_list(bk["B_rvel_vs_rec"], mids, rng),
                "root_xz_vel_m_s_vs_ae": summarize_error_list(bk["B_rvel_vs_ae"], mids, rng),
                "root_y_m_vs_rec": summarize_error_list(bk["B_ry_vs_rec"], mids, rng),
                "root_y_m_vs_ae": summarize_error_list(bk["B_ry_vs_ae"], mids, rng),
            },
            "stage_C": {
                "root_pos_m_vs_rec": summarize_error_list(bk["C_rpos_vs_rec"], mids, rng),
                "root_pos_m_vs_ae": summarize_error_list(bk["C_rpos_vs_ae"], mids, rng),
                "root_yaw_rad_vs_rec": summarize_error_list(bk["C_ryaw_vs_rec"], mids, rng),
                "root_yaw_rad_vs_ae": summarize_error_list(bk["C_ryaw_vs_ae"], mids, rng),
                "rel_joints_m_vs_rec": summarize_error_list(bk["C_relj_vs_rec"], mids, rng),
                "rel_joints_m_vs_ae": summarize_error_list(bk["C_relj_vs_ae"], mids, rng),
                "world_joints_m_vs_rec": summarize_error_list(bk["C_worldj_vs_rec"], mids, rng),
                "world_joints_m_vs_ae": summarize_error_list(bk["C_worldj_vs_ae"], mids, rng),
                "support_pos_m_vs_rec": summarize_error_list(bk["C_sup_vs_rec"], mids, rng),
                "support_pos_m_vs_ae": summarize_error_list(bk["C_sup_vs_ae"], mids, rng),
            },
            "stage_D": {
                "height_air_m": summarize_error_list(bk["D_h_air"], bk["D_h_air_mids"], rng),
                "height_contact_m": summarize_error_list(bk["D_h_con"], bk["D_h_con_mids"], rng),
                "pitch_flat_rad": summarize_error_list(bk["D_p_flt"], bk["D_p_flt_mids"], rng),
                "pitch_other_rad": summarize_error_list(bk["D_p_oth"], bk["D_p_oth_mids"], rng),
                "vel_sticking_m_s": summarize_error_list(bk["D_v_stk"], bk["D_v_stk_mids"], rng),
                "vel_sliding_m_s": summarize_error_list(bk["D_v_sld"], bk["D_v_sld_mids"], rng),
                "vel_free_m_s": summarize_error_list(bk["D_v_fre"], bk["D_v_fre_mids"], rng),
                "vel_all_m_s": summarize_error_list(bk["D_v_all"], bk["D_v_all_mids"], rng),
                "temporal_pos_cov": {
                    "sticking": summarize_temporal_pos_cov(bk["D_pcur_stk"], bk["D_pprev_stk"], bk["D_v_stk"], rng),
                    "sliding": summarize_temporal_pos_cov(bk["D_pcur_sld"], bk["D_pprev_sld"], bk["D_v_sld"], rng),
                    "free": summarize_temporal_pos_cov(bk["D_pcur_fre"], bk["D_pprev_fre"], bk["D_v_fre"], rng),
                    "all": summarize_temporal_pos_cov(bk["D_pcur_all"], bk["D_pprev_all"], bk["D_v_all"], rng),
                },
            },
        }
        by_t[str(t)] = res_t

        # Verification gate: reproduce Stage 1 P0 physical observation variances
        s1_t = stage1_ref[str(t)]
        checks = [
            ("height_air", res_t["stage_D"]["height_air_m"]["pooled"]["variance"], s1_t["height"]["air"]["pooled"]["variance"], res_t["stage_D"]["height_air_m"]["n_obs"], s1_t["height"]["air"]["n_obs"]),
            ("height_contact", res_t["stage_D"]["height_contact_m"]["pooled"]["variance"], s1_t["height"]["contact"]["pooled"]["variance"], res_t["stage_D"]["height_contact_m"]["n_obs"], s1_t["height"]["contact"]["n_obs"]),
            ("pitch_flat", res_t["stage_D"]["pitch_flat_rad"]["pooled"]["variance"], s1_t["pitch"]["flat"]["pooled"]["variance"], res_t["stage_D"]["pitch_flat_rad"]["n_obs"], s1_t["pitch"]["flat"]["n_obs"]),
            ("pitch_other", res_t["stage_D"]["pitch_other_rad"]["pooled"]["variance"], s1_t["pitch"]["other"]["pooled"]["variance"], res_t["stage_D"]["pitch_other_rad"]["n_obs"], s1_t["pitch"]["other"]["n_obs"]),
            ("vel_sticking", res_t["stage_D"]["vel_sticking_m_s"]["pooled"]["variance"], s1_t["velocity"]["sticking"]["pooled_mean_component_variance"], res_t["stage_D"]["vel_sticking_m_s"]["n_obs"] // 2, s1_t["velocity"]["sticking"]["n_obs"]),
        ]
        for cname, v_new, v_old, n_new, n_old in checks:
            rd = abs(v_new - v_old) / max(v_old, 1e-12)
            max_s1_var_rel_diff = max(max_s1_var_rel_diff, rd)
            if rd > 1e-4 or n_new != n_old:
                print(f"  [DIFF] t={t} {cname}: new={v_new:.6e} (n={n_new}) vs old={v_old:.6e} (n={n_old}), rel_diff={rd:.3e}")

    print(f"Stage 1 reproduction check: max_rel_var_diff = {max_s1_var_rel_diff:.3e}")

    # DDPM posterior variance schedule & normalized curves (relative to t=9)
    sched = json.loads(VAR_SCHED_JSON.read_text())["schedule"]
    sigma_t = {int(r["timestep"]): float(r["sigma_k_squared"]) for r in sched}
    sigma_ref = sigma_t[REF_T]

    tracked = [
        ("DDPM_posterior_var", lambda t: sigma_t[t]),
        ("Stage_A_latent_z0", lambda t: by_t[str(t)]["stage_A"]["latent_z0"]["pooled"]["variance"]),
        ("Stage_B_ric_xyz_vs_rec", lambda t: by_t[str(t)]["stage_B"]["ric_xyz_m_vs_rec"]["pooled"]["variance"]),
        ("Stage_B_ric_xyz_vs_ae", lambda t: by_t[str(t)]["stage_B"]["ric_xyz_m_vs_ae"]["pooled"]["variance"]),
        ("Stage_B_all67_vs_rec", lambda t: by_t[str(t)]["stage_B"]["all_67_vs_rec"]["pooled"]["variance"]),
        ("Stage_C_root_pos_vs_rec", lambda t: by_t[str(t)]["stage_C"]["root_pos_m_vs_rec"]["pooled"]["variance"]),
        ("Stage_C_root_yaw_vs_rec", lambda t: by_t[str(t)]["stage_C"]["root_yaw_rad_vs_rec"]["pooled"]["variance"]),
        ("Stage_C_rel_joints_vs_rec", lambda t: by_t[str(t)]["stage_C"]["rel_joints_m_vs_rec"]["pooled"]["variance"]),
        ("Stage_C_world_joints_vs_rec", lambda t: by_t[str(t)]["stage_C"]["world_joints_m_vs_rec"]["pooled"]["variance"]),
        ("Stage_C_support_pos_vs_rec", lambda t: by_t[str(t)]["stage_C"]["support_pos_m_vs_rec"]["pooled"]["variance"]),
        ("Stage_D_height_contact", lambda t: by_t[str(t)]["stage_D"]["height_contact_m"]["pooled"]["variance"]),
        ("Stage_D_height_air", lambda t: by_t[str(t)]["stage_D"]["height_air_m"]["pooled"]["variance"]),
        ("Stage_D_pitch_flat", lambda t: by_t[str(t)]["stage_D"]["pitch_flat_rad"]["pooled"]["variance"]),
        ("Stage_D_vel_sticking", lambda t: by_t[str(t)]["stage_D"]["vel_sticking_m_s"]["pooled"]["variance"]),
        ("Stage_D_vel_free", lambda t: by_t[str(t)]["stage_D"]["vel_free_m_s"]["pooled"]["variance"]),
    ]

    normalized_to_t9 = {}
    proportionality_to_ddpm = {}
    for name, fn in tracked:
        ref_val = fn(REF_T)
        normalized_to_t9[name] = {str(t): float(fn(t) / ref_val) for t in TIMESTEPS}
        proportionality_to_ddpm[name] = {
            str(t): float((fn(t) / sigma_t[t]) / (ref_val / sigma_ref)) for t in TIMESTEPS
        }

    out = {
        "verification": {
            "stage1_reproduction_max_rel_var_diff": float(max_s1_var_rel_diff),
            "mse_equals_var_plus_bias2_tolerance": 1e-10,
            "n_source_motions": 64,
            "reference_timestep": REF_T,
        },
        "ddpm_posterior_variance": {str(t): sigma_t[t] for t in TIMESTEPS},
        "ae_reconstruction_baseline": ae_baseline,
        "by_timestep": by_t,
        "normalized_to_t9": normalized_to_t9,
        "proportionality_to_ddpm_normalized_t9": proportionality_to_ddpm,
    }
    out_file = OUT_DIR / "propagation_results.json"
    out_file.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
