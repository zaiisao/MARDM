"""5-fold grouped CV evaluation of physical likelihood variance schedules (Models A-I)."""
import csv
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRANSFER_DIR = ROOT / "research/physical-likelihood-transfer"
PIDM_DIR = ROOT / "research/pidm-timestep-recovery"
DIAG_DIR = Path(__file__).resolve().parent
OUT_DIR = DIAG_DIR / "results/cv"

PIDM_PROXY_NPZ = Path("/disk4/jaehoon/pidm_timestep_recovery_20261218/pidm_proxy_frame_level.npz")
TIMESTEPS = [0, 4, 9, 19, 29, 39, 49]
RESIDUALS = [
    ("height_air", 1),
    ("height_contact", 1),
    ("pitch_flat", 1),
    ("pitch_other", 1),
    ("vel_sticking", 2),
    ("vel_sliding", 2),
    ("vel_free", 2),
]
BOOTSTRAP_RESAMPLES = 4000
SEED = 20261218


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


def make_5fold_splits(panel_indices, seed=SEED):
    rng = np.random.default_rng(seed)
    perm = np.array(sorted(panel_indices), dtype=np.int32)
    rng.shuffle(perm)
    folds = np.array_split(perm, 5)
    return [set(f.tolist()) for f in folds]


def extract_residual_arrays(npz_rec, npz_pred, rec_by_panel, pred_by_key, panel_indices, cal):
    """Extract aligned R (clean recorded) and R_hat (predicted) per (residual, timestep, motion)."""
    data = {res: {t: {} for t in TIMESTEPS} for res, _ in RESIDUALS}
    air_mean = float(cal["air_height_mean"])

    for pidx in panel_indices:
        ri = rec_by_panel[pidx]
        rvf = npz_rec["valid_frame"][ri]
        rvv = npz_rec["valid_velocity"][ri]
        rcs = npz_rec["contact_state"][ri]
        rtc = npz_rec["transition_class"][ri]
        vv_mask = rvf & rvv & (rtc >= 0)

        h_rec = npz_rec["height_m"][ri].astype(np.float64)
        p_rec = npz_rec["pitch_residual_rad"][ri].astype(np.float64)
        v_rec = npz_rec["velocity_xz_m_s"][ri].astype(np.float64)

        m_air = rvf & (rcs == 0)
        m_con = rvf & (rcs > 0)
        m_flt = rvf & ((rcs == 1) | (rcs == 2))
        m_oth = rvf & ~((rcs == 1) | (rcs == 2))
        m_stk = vv_mask & (rtc == 0)
        m_sld = vv_mask & (rtc == 1)
        m_fre = vv_mask & (rtc == 2)

        for t in TIMESTEPS:
            h_r_list, h_p_list = [], []
            hc_r_list, hc_p_list = [], []
            pf_r_list, pf_p_list = [], []
            po_r_list, po_p_list = [], []
            vs_r_list, vs_p_list = [], []
            vl_r_list, vl_p_list = [], []
            vf_r_list, vf_p_list = [], []

            for slot in (0, 1):
                si = pred_by_key[(pidx, slot, t)]
                hp = npz_pred["height_m"][si].astype(np.float64)
                pp = npz_pred["pitch_residual_rad"][si].astype(np.float64)
                vp = npz_pred["velocity_xz_m_s"][si].astype(np.float64)

                if m_air.any():
                    h_r_list.append(h_rec[m_air] - air_mean)
                    h_p_list.append(hp[m_air] - air_mean)
                if m_con.any():
                    hc_r_list.append(h_rec[m_con])
                    hc_p_list.append(hp[m_con])
                if m_flt.any():
                    pf_r_list.append(p_rec[m_flt])
                    pf_p_list.append(pp[m_flt])
                if m_oth.any():
                    po_r_list.append(p_rec[m_oth])
                    po_p_list.append(pp[m_oth])
                if m_stk.any():
                    vs_r_list.append(v_rec[m_stk])
                    vs_p_list.append(vp[m_stk])
                if m_sld.any():
                    vl_r_list.append(v_rec[m_sld])
                    vl_p_list.append(vp[m_sld])
                if m_fre.any():
                    vf_r_list.append(v_rec[m_fre])
                    vf_p_list.append(vp[m_fre])

            pairs = [
                ("height_air", h_r_list, h_p_list),
                ("height_contact", hc_r_list, hc_p_list),
                ("pitch_flat", pf_r_list, pf_p_list),
                ("pitch_other", po_r_list, po_p_list),
                ("vel_sticking", vs_r_list, vs_p_list),
                ("vel_sliding", vl_r_list, vl_p_list),
                ("vel_free", vf_r_list, vf_p_list),
            ]
            for rname, rl, pl in pairs:
                if rl:
                    data[rname][t][pidx] = (np.concatenate(rl, axis=0), np.concatenate(pl, axis=0))
    return data


def fit_moments_and_verify(r_arr, rhat_arr, dim):
    """Compute moments on training data and verify Sigma_Rhat == Sigma_R + V_cent + C + C^T."""
    n = len(r_arr)
    if dim == 1:
        r = r_arr.reshape(-1, 1)
        rh = rhat_arr.reshape(-1, 1)
    else:
        r = r_arr.reshape(-1, 2)
        rh = rhat_arr.reshape(-1, 2)
    e = rh - r
    mu_r = r.mean(axis=0)
    mu_rh = rh.mean(axis=0)
    b = e.mean(axis=0)

    rc = r - mu_r
    rhc = rh - mu_rh
    ec = e - b

    sig_r = (rc.T @ rc) / n
    sig_rh = (rhc.T @ rhc) / n
    v_cent = (ec.T @ ec) / n
    mse = (e.T @ e) / n
    c_re = (rc.T @ ec) / n

    id_err = float(np.max(np.abs(sig_rh - (sig_r + v_cent + c_re + c_re.T))))
    mse_err = float(np.max(np.abs(mse - (v_cent + np.outer(b, b)))))
    if id_err > 1e-10 or mse_err > 1e-10:
        raise AssertionError(f"Moment identity failed: id_err={id_err}, mse_err={mse_err}")

    # Affine regression R ~ a + W R_hat (with tiny ridge fallback if singular)
    reg = sig_rh + 1e-12 * np.eye(dim)
    cov_r_rh = (rc.T @ rhc) / n
    W = cov_r_rh @ np.linalg.inv(reg)
    a = mu_r - W @ mu_rh
    res_aff = r - (a[None, :] + rh @ W.T)
    v_cond = (res_aff.T @ res_aff) / n

    return {
        "n": n,
        "mu_r": mu_r,
        "mu_rh": mu_rh,
        "bias": b,
        "sig_r": sig_r,
        "sig_rh": sig_rh,
        "v_cent": v_cent,
        "mse": mse,
        "c_re": c_re,
        "W": W,
        "a": a,
        "v_cond": v_cond,
        "id_err": id_err,
        "mse_err": mse_err,
    }


def eval_expected_nll_and_calib(r_arr, rhat_arr, m_pred, cov_pred, s_mat, dim):
    """Analytic expected NLL of U = R + eps (eps ~ N(0, S)) and clean calibration metrics."""
    r = r_arr.reshape(-1, dim)
    rh = rhat_arr.reshape(-1, dim)
    diff = r - m_pred(rh)  # [N, d]

    sign, logdet = np.linalg.slogdet(cov_pred)
    if sign <= 0:
        raise ValueError("Non-PD covariance")
    inv_cov = np.linalg.inv(cov_pred)

    quad_r = np.sum((diff @ inv_cov) * diff, axis=1)  # [N]
    tr_s = float(np.trace(inv_cov @ s_mat))
    nll_u = 0.5 * (dim * math.log(2.0 * math.pi) + logdet + quad_r + tr_s)
    # Per-DOF standardized error for U: (quad_r + tr_s) / dim (ideal = 1.0)
    std_u = (quad_r + tr_s) / dim
    # Clean residual standardized error under cov_pred: quad_r / dim
    std_r_pred = quad_r / dim
    # Coverage against U-scale (using 95% chi2 threshold: 1.96^2=3.8415 for d=1, 5.9915 for d=2)
    chi2_95 = 3.841458820694124 if dim == 1 else 5.991464547107979
    cov95_r_under_pred = (quad_r <= chi2_95).astype(np.float64)

    # Clean calibration using cov_clean = cov_pred - s_mat if PD
    cov_clean = cov_pred - s_mat
    eig_min = float(np.linalg.eigvalsh(cov_clean).min())
    if eig_min > 1e-12:
        inv_clean = np.linalg.inv(cov_clean)
        quad_clean = np.sum((diff @ inv_clean) * diff, axis=1)
        std_r_clean = quad_clean / dim
        cov95_clean = (quad_clean <= chi2_95).astype(np.float64)
    else:
        std_r_clean = np.full(len(r), np.nan)
        cov95_clean = np.full(len(r), np.nan)

    return {
        "nll_u_per_dof": nll_u / dim,
        "std_u": std_u,
        "std_r_pred": std_r_pred,
        "cov95_r_under_pred": cov95_r_under_pred,
        "std_r_clean": std_r_clean,
        "cov95_clean": cov95_clean,
        "raw_bias_l2": np.linalg.norm(diff, axis=1),
        "signed_diff_mean": diff.mean(axis=0),
    }


def diag_mat(M):
    """Project 2x2 matrix to isotropic scalar * I (matching PhysMARD's isotropic velocity)."""
    if M.shape == (1, 1):
        return M.copy()
    v = 0.5 * float(np.trace(M))
    return v * np.eye(2)


def run_cv_for_model(model_name, data, folds, panel_indices, scales, sigma_t, c_orig, c_recal, rng):
    """Run 5-fold grouped CV for a single generator (P0, Constant_J3, or PIDM_J3)."""
    # First verify moment identities on full dataset per (res, t)
    full_moments = {res: {} for res, _ in RESIDUALS}
    for res, dim in RESIDUALS:
        for t in TIMESTEPS:
            rs = [data[res][t][p][0] for p in panel_indices if p in data[res][t]]
            phs = [data[res][t][p][1] for p in panel_indices if p in data[res][t]]
            full_moments[res][t] = fit_moments_and_verify(
                np.concatenate(rs, axis=0), np.concatenate(phs, axis=0), dim
            )

    # Model list
    model_names = [
        "A_fixed_tol",
        "B_pdf_orig",
        "C_pdf_recal",
        "D_pdf_cv_global",
        "D_pdf_cv_per_res",
        "E_const_iso",
        "E_const_full",
        "F_add_cent_iso",
        "F_add_cent_full",
        "G_add_mse_iso",
        "G_add_mse_full",
        "H_bias_corr_iso",
        "H_bias_corr_full",
        "I_affine_iso",
        "I_affine_full",
    ]

    # Collect held-out per-motion scores: scores[mname][res][t][pidx] = dict of scalar means
    heldout = {mn: {res: {t: {} for t in TIMESTEPS} for res, _ in RESIDUALS} for mn in model_names}
    fold_fitted_params = []

    for fi, test_set in enumerate(folds):
        train_set = [p for p in panel_indices if p not in test_set]

        # Fit moments on training fold
        tr_mom = {res: {} for res, _ in RESIDUALS}
        for res, dim in RESIDUALS:
            for t in TIMESTEPS:
                rs = [data[res][t][p][0] for p in train_set if p in data[res][t]]
                phs = [data[res][t][p][1] for p in train_set if p in data[res][t]]
                tr_mom[res][t] = fit_moments_and_verify(
                    np.concatenate(rs, axis=0), np.concatenate(phs, axis=0), dim
                )

        # Fit D (PDF schedule with statistically optimized coefficient on training folds)
        num_glob, den_glob = 0.0, 0.0
        alpha_per_res = {}
        gamma_per_res = {}
        const_full_per_res = {}
        for res, dim in RESIDUALS:
            s_val = scales[res] ** 2
            s_mat = s_val * np.eye(dim)
            inv_s = np.eye(dim) / s_val
            num_r, den_r = 0.0, 0.0
            sum_m_plus_s = np.zeros((dim, dim))
            tot_n = 0
            for t in TIMESTEPS:
                mm = tr_mom[res][t]
                n_jt = mm["n"]
                tr_val = float(np.trace(inv_s @ (mm["mse"] + s_mat)))
                num_r += n_jt * (tr_val / sigma_t[t])
                den_r += n_jt * dim
                num_glob += n_jt * (tr_val / sigma_t[t])
                den_glob += n_jt * dim
                sum_m_plus_s += n_jt * (mm["mse"] + s_mat)
                tot_n += n_jt
            alpha_per_res[res] = num_r / den_r
            mean_ms = sum_m_plus_s / tot_n
            const_full_per_res[res] = mean_ms
            gamma_per_res[res] = float(np.trace(inv_s @ mean_ms)) / dim
        alpha_glob = num_glob / den_glob
        fold_fitted_params.append(
            {
                "fold": fi,
                "c_opt_global": float(1.0 / alpha_glob),
                "c_opt_per_res": {r: float(1.0 / v) for r, v in alpha_per_res.items()},
                "gamma_const": gamma_per_res,
            }
        )

        # Evaluate on held-out test_set motions
        for res, dim in RESIDUALS:
            s_val = scales[res] ** 2
            s_mat = s_val * np.eye(dim)
            for t in TIMESTEPS:
                mm = tr_mom[res][t]
                specs = {
                    "A_fixed_tol": (lambda rh: rh, s_mat),
                    "B_pdf_orig": (lambda rh: rh, (sigma_t[t] / c_orig) * s_mat),
                    "C_pdf_recal": (lambda rh: rh, (sigma_t[t] / c_recal) * s_mat),
                    "D_pdf_cv_global": (lambda rh: rh, (alpha_glob * sigma_t[t]) * s_mat),
                    "D_pdf_cv_per_res": (lambda rh, a=alpha_per_res[res]: rh, (alpha_per_res[res] * sigma_t[t]) * s_mat),
                    "E_const_iso": (lambda rh: rh, gamma_per_res[res] * s_mat),
                    "E_const_full": (lambda rh: rh, const_full_per_res[res]),
                    "F_add_cent_iso": (lambda rh: rh, s_mat + diag_mat(mm["v_cent"])),
                    "F_add_cent_full": (lambda rh: rh, s_mat + mm["v_cent"]),
                    "G_add_mse_iso": (lambda rh: rh, s_mat + diag_mat(mm["mse"])),
                    "G_add_mse_full": (lambda rh: rh, s_mat + mm["mse"]),
                    "H_bias_corr_iso": (lambda rh, b=mm["bias"]: rh - b[None, :], s_mat + diag_mat(mm["v_cent"])),
                    "H_bias_corr_full": (lambda rh, b=mm["bias"]: rh - b[None, :], s_mat + mm["v_cent"]),
                    "I_affine_iso": (
                        lambda rh, a=mm["a"], W=mm["W"]: a[None, :] + rh @ W.T,
                        s_mat + diag_mat(mm["v_cond"]),
                    ),
                    "I_affine_full": (
                        lambda rh, a=mm["a"], W=mm["W"]: a[None, :] + rh @ W.T,
                        s_mat + mm["v_cond"],
                    ),
                }

                for pidx in test_set:
                    if pidx not in data[res][t]:
                        continue
                    r_m, rh_m = data[res][t][pidx]
                    for mn, (m_fn, cov_p) in specs.items():
                        ev = eval_expected_nll_and_calib(r_m, rh_m, m_fn, cov_p, s_mat, dim)
                        heldout[mn][res][t][pidx] = {
                            "nll_u_per_dof": float(ev["nll_u_per_dof"].mean()),
                            "std_u": float(ev["std_u"].mean()),
                            "std_r_pred": float(ev["std_r_pred"].mean()),
                            "cov95_r_under_pred": float(ev["cov95_r_under_pred"].mean()),
                            "std_r_clean": float(np.nanmean(ev["std_r_clean"]))
                            if np.isfinite(ev["std_r_clean"]).any()
                            else np.nan,
                            "cov95_clean": float(np.nanmean(ev["cov95_clean"]))
                            if np.isfinite(ev["cov95_clean"]).any()
                            else np.nan,
                            "abs_bias": float(np.linalg.norm(ev["signed_diff_mean"])),
                        }

    # Aggregate motion-level bootstrap CIs per (model, res, t) and macro-averaged across (res, t)
    summary = {}
    macro = {}
    for mn in model_names:
        summary[mn] = {}
        motion_macro_nll = {p: [] for p in panel_indices}
        motion_macro_std_u = {p: [] for p in panel_indices}
        motion_macro_cov_pred = {p: [] for p in panel_indices}
        motion_macro_abs_bias = {p: [] for p in panel_indices}

        for res, _ in RESIDUALS:
            summary[mn][res] = {}
            for t in TIMESTEPS:
                d_rt = heldout[mn][res][t]
                m_keys = sorted(d_rt.keys())
                nlls = [d_rt[p]["nll_u_per_dof"] for p in m_keys]
                stdu = [d_rt[p]["std_u"] for p in m_keys]
                stdrp = [d_rt[p]["std_r_pred"] for p in m_keys]
                covp = [d_rt[p]["cov95_r_under_pred"] for p in m_keys]
                stdc = [d_rt[p]["std_r_clean"] for p in m_keys]
                covc = [d_rt[p]["cov95_clean"] for p in m_keys]
                ab = [d_rt[p]["abs_bias"] for p in m_keys]

                for p in m_keys:
                    motion_macro_nll[p].append(d_rt[p]["nll_u_per_dof"])
                    motion_macro_std_u[p].append(d_rt[p]["std_u"])
                    motion_macro_cov_pred[p].append(d_rt[p]["cov95_r_under_pred"])
                    motion_macro_abs_bias[p].append(d_rt[p]["abs_bias"])

                summary[mn][res][str(t)] = {
                    "nll_u_per_dof": bootstrap_ci(nlls, rng),
                    "std_u": bootstrap_ci(stdu, rng),
                    "std_r_pred": bootstrap_ci(stdrp, rng),
                    "cov95_r_under_pred": bootstrap_ci(covp, rng),
                    "std_r_clean": bootstrap_ci(stdc, rng),
                    "cov95_clean": bootstrap_ci(covc, rng),
                    "abs_bias": bootstrap_ci(ab, rng),
                }

        macro[mn] = {
            "nll_u_per_dof": bootstrap_ci([np.mean(motion_macro_nll[p]) for p in panel_indices], rng),
            "std_u": bootstrap_ci([np.mean(motion_macro_std_u[p]) for p in panel_indices], rng),
            "cov95_r_under_pred": bootstrap_ci([np.mean(motion_macro_cov_pred[p]) for p in panel_indices], rng),
            "abs_bias": bootstrap_ci([np.mean(motion_macro_abs_bias[p]) for p in panel_indices], rng),
        }

    # Paired bootstrap difference vs A_fixed_tol and vs B_pdf_orig for macro NLL
    paired_vs_B = {}
    b_nlls = np.array(
        [np.mean([heldout["B_pdf_orig"][res][t][p]["nll_u_per_dof"] for res, _ in RESIDUALS for t in TIMESTEPS if p in heldout["B_pdf_orig"][res][t]]) for p in panel_indices]
    )
    for mn in model_names:
        m_nlls = np.array(
            [np.mean([heldout[mn][res][t][p]["nll_u_per_dof"] for res, _ in RESIDUALS for t in TIMESTEPS if p in heldout[mn][res][t]]) for p in panel_indices]
        )
        paired_vs_B[mn] = bootstrap_ci(m_nlls - b_nlls, rng)

    # Compact moment table for full dataset
    moment_export = {}
    for res, dim in RESIDUALS:
        moment_export[res] = {}
        for t in TIMESTEPS:
            mm = full_moments[res][t]
            moment_export[res][str(t)] = {
                "n": mm["n"],
                "mu_r": mm["mu_r"].tolist(),
                "bias": mm["bias"].tolist(),
                "var_r": np.diag(mm["sig_r"]).tolist(),
                "var_rhat": np.diag(mm["sig_rh"]).tolist(),
                "var_cent": np.diag(mm["v_cent"]).tolist(),
                "mse": np.diag(mm["mse"]).tolist(),
                "cov_r_e": np.diag(mm["c_re"]).tolist(),
                "var_cond": np.diag(mm["v_cond"]).tolist(),
                "identity_err": mm["id_err"],
            }

    return {
        "model": model_name,
        "fold_fitted_params": fold_fitted_params,
        "moments": moment_export,
        "macro_summary": macro,
        "macro_nll_diff_vs_B_pdf_orig": paired_vs_B,
        "by_residual_timestep": summary,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    cal = json.loads((TRANSFER_DIR / "calibration_parameters.json").read_text())["J3_common_and_native"]
    scales = {
        "height_air": float(cal["air_height_sd"]),
        "height_contact": float(cal["contact_height_sd"]),
        "pitch_flat": float(cal["flat_pitch_sd"]),
        "pitch_other": float(cal["other_pitch_sd"]),
        "vel_sticking": float(cal["stick_speed_sd"]),
        "vel_sliding": float(cal["slide_speed_sd"]),
        "vel_free": float(cal["free_speed_sd"]),
    }

    var_sched = json.loads((PIDM_DIR / "results/variance_schedule.json").read_text())
    c_orig = float(var_sched["coefficient"])
    sigma_t = {int(r["timestep"]): float(r["sigma_k_squared"]) for r in var_sched["schedule"]}

    s2 = json.loads((DIAG_DIR / "results/stage2_calibration.json").read_text())
    c_recal = float(s2["initialization"]["perspective_A_actual_training"]["summary"]["selected_coefficient"])

    meta = [json.loads(line) for line in (TRANSFER_DIR / "per_motion_results.jsonl").read_text().splitlines()]
    npz_f = np.load(TRANSFER_DIR / "frame_level_physical_residuals.npz", allow_pickle=False)
    npz = {
        k: npz_f[k]
        for k in ("height_m", "pitch_residual_rad", "velocity_xz_m_s", "contact_state", "transition_class", "valid_frame", "valid_velocity")
    }
    pidm_f = np.load(PIDM_PROXY_NPZ, allow_pickle=False)
    pidm_npz = {k: pidm_f[k] for k in pidm_f.files}

    rec_by_panel, p0_by_key, j3_by_key = {}, {}, {}
    for i, m in enumerate(meta):
        if m["calibration"] != "J3_common":
            continue
        pidx = int(m["panel_index"])
        if m["source"] == "recorded_ground_truth":
            rec_by_panel[pidx] = i
        elif m["source"] == "training_two_call_DDIM" and m["generator_weights"] == "ema":
            key = (pidx, int(m["seed_slot"]), int(m["timestep"]))
            if m["generator_checkpoint"] == "P0":
                p0_by_key[key] = i
            elif m["generator_checkpoint"] == "J3":
                j3_by_key[key] = i

    pidm_by_key = {
        (int(pidm_npz["panel_index"][i]), int(pidm_npz["seed_slot"][i]), int(pidm_npz["timestep"][i])): i
        for i in range(len(pidm_npz["panel_index"]))
    }

    panel_indices = sorted(rec_by_panel.keys())
    assert len(panel_indices) == 64
    folds = make_5fold_splits(panel_indices, seed=SEED)

    # Reconcile Stage 1 velocity variance discrepancy directly on P0 t=49
    d_p0 = extract_residual_arrays(npz, npz, rec_by_panel, p0_by_key, panel_indices, cal)
    v49 = np.concatenate([d_p0["vel_sticking"][49][p][1] - d_p0["vel_sticking"][49][p][0] for p in panel_indices], axis=0)
    vx, vz = v49[:, 0], v49[:, 1]
    var_concat = float(np.concatenate([vx, vz]).var(ddof=0))
    var_mean_comp = 0.5 * (float(vx.var(ddof=0)) + float(vz.var(ddof=0)))
    bias_term = 0.25 * float((vx.mean() - vz.mean()) ** 2)
    reconciliation = {
        "var_concat": var_concat,
        "var_mean_component": var_mean_comp,
        "quarter_bias_diff_sq": bias_term,
        "identity_err": abs(var_concat - (var_mean_comp + bias_term)),
    }
    print("Stage 1 reconciliation:", reconciliation)

    d_j3 = extract_residual_arrays(npz, npz, rec_by_panel, j3_by_key, panel_indices, cal)
    d_pidm = extract_residual_arrays(npz, pidm_npz, rec_by_panel, pidm_by_key, panel_indices, cal)

    results = {
        "config": {
            "n_motions": 64,
            "n_folds": 5,
            "fold_sizes": [len(f) for f in folds],
            "c_orig": c_orig,
            "c_recal": c_recal,
            "timesteps": TIMESTEPS,
        },
        "stage1_velocity_reconciliation": reconciliation,
        "models": {
            "P0": run_cv_for_model("P0", d_p0, folds, panel_indices, scales, sigma_t, c_orig, c_recal, rng),
            "Constant_J3": run_cv_for_model("Constant_J3", d_j3, folds, panel_indices, scales, sigma_t, c_orig, c_recal, rng),
            "PIDM_J3": run_cv_for_model("PIDM_J3", d_pidm, folds, panel_indices, scales, sigma_t, c_orig, c_recal, rng),
        },
    }

    (OUT_DIR / "cv_results.json").write_text(json.dumps(results, indent=2) + "\n")

    # Export macro CSV
    with (OUT_DIR / "macro_comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generator", "variance_model", "nll_u_mean", "nll_u_ci_lo", "nll_u_ci_hi", "diff_vs_B", "std_u_mean", "cov95_pred", "abs_bias"])
        for gname, gdata in results["models"].items():
            for mn, ms in gdata["macro_summary"].items():
                diff_b = gdata["macro_nll_diff_vs_B_pdf_orig"][mn]["mean"]
                w.writerow([
                    gname, mn,
                    f"{ms['nll_u_per_dof']['mean']:.6f}",
                    f"{ms['nll_u_per_dof']['ci_low']:.6f}",
                    f"{ms['nll_u_per_dof']['ci_high']:.6f}",
                    f"{diff_b:.6f}",
                    f"{ms['std_u']['mean']:.4f}",
                    f"{ms['cov95_r_under_pred']['mean']:.4f}",
                    f"{ms['abs_bias']['mean']:.5f}",
                ])
    print("Saved cv_results.json and macro_comparison.csv")


if __name__ == "__main__":
    main()
