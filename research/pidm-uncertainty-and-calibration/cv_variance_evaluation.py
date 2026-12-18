"""5-fold source-family-grouped CV evaluation of physical likelihood variance schedules."""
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


def source_family(motion_id):
    return motion_id[1:] if motion_id.startswith("M") else motion_id


def bootstrap_ci(values, rng, n_boot=BOOTSTRAP_RESAMPLES):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n_families": 0}
    if len(values) == 1:
        v = float(values[0])
        return {"mean": v, "ci_low": v, "ci_high": v, "n_families": 1}
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(values.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_families": int(len(values)),
    }


def make_family_5fold_splits(panel_to_family, panel_to_mid, seed=SEED):
    families = sorted(set(panel_to_family.values()))
    rng = np.random.default_rng(seed)
    perm = np.array(families, dtype=object)
    rng.shuffle(perm)
    fam_folds = [set(f.tolist()) for f in np.array_split(perm, 5)]
    panel_folds = []
    for ff in fam_folds:
        p_set = {p for p, fam in panel_to_family.items() if fam in ff}
        tr_fam = set(families) - ff
        assert len(ff & tr_fam) == 0, "Source family leakage!"
        te_mids = {panel_to_mid[p] for p in p_set}
        tr_mids = {panel_to_mid[p] for p in panel_to_family if p not in p_set}
        assert len(te_mids & tr_mids) == 0, "Motion ID leakage!"
        panel_folds.append(p_set)
    return panel_folds, fam_folds


def extract_residual_arrays(npz_rec, npz_pred, rec_by_panel, pred_by_key, panel_indices, cal):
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
            buckets = [[] for _ in range(14)]
            for slot in (0, 1):
                si = pred_by_key[(pidx, slot, t)]
                hp = npz_pred["height_m"][si].astype(np.float64)
                pp = npz_pred["pitch_residual_rad"][si].astype(np.float64)
                vp = npz_pred["velocity_xz_m_s"][si].astype(np.float64)
                for k, (mask, arr_r, arr_p, shift) in enumerate((
                    (m_air, h_rec, hp, air_mean),
                    (m_con, h_rec, hp, 0.0),
                    (m_flt, p_rec, pp, 0.0),
                    (m_oth, p_rec, pp, 0.0),
                    (m_stk, v_rec, vp, 0.0),
                    (m_sld, v_rec, vp, 0.0),
                    (m_fre, v_rec, vp, 0.0),
                )):
                    if mask.any():
                        buckets[2 * k].append(arr_r[mask] - shift)
                        buckets[2 * k + 1].append(arr_p[mask] - shift)

            for k, (rname, _) in enumerate(RESIDUALS):
                if buckets[2 * k]:
                    data[rname][t][pidx] = (
                        np.concatenate(buckets[2 * k], axis=0),
                        np.concatenate(buckets[2 * k + 1], axis=0),
                    )
    return data


def fit_moments_and_verify(r_arr, rhat_arr, dim):
    n = len(r_arr)
    r = r_arr.reshape(-1, dim)
    rh = rhat_arr.reshape(-1, dim)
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


def eval_expected_nll_and_calib(r_arr, rhat_arr, m_pred, cov_pred, s_mat, dim, eps_draws):
    """Analytic expected NLL of U = R + eps and separate U vs clean-R calibration."""
    r = r_arr.reshape(-1, dim)
    rh = rhat_arr.reshape(-1, dim)
    diff = r - m_pred(rh)

    sign, logdet = np.linalg.slogdet(cov_pred)
    if sign <= 0:
        raise ValueError("Non-PD covariance")
    inv_cov = np.linalg.inv(cov_pred)

    quad_r = np.sum((diff @ inv_cov) * diff, axis=1)
    tr_s = float(np.trace(inv_cov @ s_mat))
    nll_u = 0.5 * (dim * math.log(2.0 * math.pi) + logdet + quad_r + tr_s)
    ms_mahal_u = (quad_r + tr_s) / dim

    chi2_95 = 3.841458820694124 if dim == 1 else 5.991464547107979
    # Virtual-observation 95% coverage using 16 deterministic Gaussian noise draws per obs
    # eps_draws has shape [N, 16, dim]
    u_diff = diff[:, None, :] + eps_draws
    quad_u = np.einsum("nkd,de,nke->nk", u_diff, inv_cov, u_diff)
    cov95_u = (quad_u <= chi2_95).mean(axis=1)

    # Clean-residual coverage & standardized error using cov_clean = cov_pred - s_mat
    cov_clean = cov_pred - s_mat
    if float(np.linalg.eigvalsh(cov_clean).min()) > 1e-12:
        inv_clean = np.linalg.inv(cov_clean)
        quad_clean = np.sum((diff @ inv_clean) * diff, axis=1)
        ms_mahal_clean = quad_clean / dim
        cov95_clean = (quad_clean <= chi2_95).astype(np.float64)
    else:
        ms_mahal_clean = np.full(len(r), np.nan)
        cov95_clean = np.full(len(r), np.nan)

    return {
        "nll_u_per_dof": nll_u / dim,
        "mean_sq_mahalanobis_u_per_dof": ms_mahal_u,
        "cov95_u": cov95_u,
        "mean_sq_mahalanobis_clean_per_dof": ms_mahal_clean,
        "cov95_clean": cov95_clean,
        "abs_bias": np.linalg.norm(diff, axis=1),
        "signed_diff_mean": diff.mean(axis=0),
    }


def diag_mat(M):
    if M.shape == (1, 1):
        return M.copy()
    return (0.5 * float(np.trace(M))) * np.eye(2)


def run_cv_for_model(
    model_name, data, folds, panel_indices, panel_to_family, scales, sigma_t, c_orig, c_recal, rng
):
    full_moments = {res: {} for res, _ in RESIDUALS}
    for res, dim in RESIDUALS:
        for t in TIMESTEPS:
            rs = [data[res][t][p][0] for p in panel_indices if p in data[res][t]]
            phs = [data[res][t][p][1] for p in panel_indices if p in data[res][t]]
            full_moments[res][t] = fit_moments_and_verify(
                np.concatenate(rs, axis=0), np.concatenate(phs, axis=0), dim
            )

    # Pre-generate deterministic noise draws for virtual-observation coverage cov95_u
    eps_rng = np.random.default_rng(SEED + 999)
    eps_cache = {}
    for res, dim in RESIDUALS:
        sd = scales[res]
        for pidx in panel_indices:
            if pidx in data[res][0]:
                n_obs = len(data[res][0][pidx][0])
                eps_cache[(res, pidx)] = eps_rng.normal(0.0, sd, size=(n_obs, 16, dim))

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
        "U_uncond_iso",
        "U_uncond_full",
    ]

    heldout = {mn: {res: {t: {} for t in TIMESTEPS} for res, _ in RESIDUALS} for mn in model_names}
    fold_fitted_params = []
    panel_to_fold = {}

    for fi, test_set in enumerate(folds):
        for p in test_set:
            panel_to_fold[str(p)] = fi
        train_set = [p for p in panel_indices if p not in test_set]
        assert len(set(train_set) & set(test_set)) == 0

        tr_mom = {res: {} for res, _ in RESIDUALS}
        for res, dim in RESIDUALS:
            for t in TIMESTEPS:
                rs = [data[res][t][p][0] for p in train_set if p in data[res][t]]
                phs = [data[res][t][p][1] for p in train_set if p in data[res][t]]
                tr_mom[res][t] = fit_moments_and_verify(
                    np.concatenate(rs, axis=0), np.concatenate(phs, axis=0), dim
                )

        num_glob, den_glob = 0.0, 0.0
        alpha_per_res, gamma_per_res, const_full_per_res = {}, {}, {}
        for res, dim in RESIDUALS:
            s_val = scales[res] ** 2
            s_mat = s_val * np.eye(dim)
            inv_s = np.eye(dim) / s_val
            num_r, den_r, tot_n = 0.0, 0.0, 0
            sum_ms = np.zeros((dim, dim))
            for t in TIMESTEPS:
                mm = tr_mom[res][t]
                n_jt = mm["n"]
                tr_val = float(np.trace(inv_s @ (mm["mse"] + s_mat)))
                num_r += n_jt * (tr_val / sigma_t[t])
                den_r += n_jt * dim
                num_glob += n_jt * (tr_val / sigma_t[t])
                den_glob += n_jt * dim
                sum_ms += n_jt * (mm["mse"] + s_mat)
                tot_n += n_jt
            alpha_per_res[res] = num_r / den_r
            const_full_per_res[res] = sum_ms / tot_n
            gamma_per_res[res] = float(np.trace(inv_s @ const_full_per_res[res])) / dim
        alpha_glob = num_glob / den_glob

        fold_export = {
            "fold": fi,
            "test_panel_indices": sorted(test_set),
            "test_families": sorted({panel_to_family[p] for p in test_set}),
            "c_opt_global": float(1.0 / alpha_glob),
            "c_opt_per_res": {r: float(1.0 / v) for r, v in alpha_per_res.items()},
            "gamma_const": gamma_per_res,
            "residuals": {},
        }

        for res, dim in RESIDUALS:
            s_val = scales[res] ** 2
            s_mat = s_val * np.eye(dim)
            fold_export["residuals"][res] = {}
            for t in TIMESTEPS:
                mm = tr_mom[res][t]
                fold_export["residuals"][res][str(t)] = {
                    "mu_r": mm["mu_r"].tolist(),
                    "bias": mm["bias"].tolist(),
                    "sig_r": mm["sig_r"].tolist(),
                    "v_cent": mm["v_cent"].tolist(),
                    "mse": mm["mse"].tolist(),
                    "c_re": mm["c_re"].tolist(),
                    "W": mm["W"].tolist(),
                    "a": mm["a"].tolist(),
                    "v_cond": mm["v_cond"].tolist(),
                }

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
                    "U_uncond_iso": (
                        lambda rh, m=mm["mu_r"]: np.broadcast_to(m[None, :], rh.shape),
                        s_mat + diag_mat(mm["sig_r"]),
                    ),
                    "U_uncond_full": (
                        lambda rh, m=mm["mu_r"]: np.broadcast_to(m[None, :], rh.shape),
                        s_mat + mm["sig_r"],
                    ),
                }

                for pidx in test_set:
                    if pidx not in data[res][t]:
                        continue
                    r_m, rh_m = data[res][t][pidx]
                    eps_m = eps_cache[(res, pidx)]
                    for mn, (m_fn, cov_p) in specs.items():
                        ev = eval_expected_nll_and_calib(r_m, rh_m, m_fn, cov_p, s_mat, dim, eps_m)
                        heldout[mn][res][t][pidx] = {
                            "nll_u_per_dof": float(ev["nll_u_per_dof"].mean()),
                            "mean_sq_mahalanobis_u_per_dof": float(ev["mean_sq_mahalanobis_u_per_dof"].mean()),
                            "cov95_u": float(ev["cov95_u"].mean()),
                            "mean_sq_mahalanobis_clean_per_dof": float(np.nanmean(ev["mean_sq_mahalanobis_clean_per_dof"]))
                            if np.isfinite(ev["mean_sq_mahalanobis_clean_per_dof"]).any()
                            else np.nan,
                            "cov95_clean": float(np.nanmean(ev["cov95_clean"]))
                            if np.isfinite(ev["cov95_clean"]).any()
                            else np.nan,
                            "abs_bias": float(np.linalg.norm(ev["signed_diff_mean"])),
                        }
        fold_fitted_params.append(fold_export)

    # Aggregate by source family (59 families), then bootstrap over families
    families = sorted(set(panel_to_family.values()))
    fam_to_panels = {fam: [p for p, f in panel_to_family.items() if f == fam] for fam in families}

    def family_agg(vals_by_panel):
        out_f = []
        for fam in families:
            pvals = [vals_by_panel[p] for p in fam_to_panels[fam] if p in vals_by_panel and np.isfinite(vals_by_panel[p])]
            if pvals:
                out_f.append(float(np.mean(pvals)))
        return out_f

    summary, macro, paired_vs_B = {}, {}, {}
    b_macro_by_fam = {}
    for fam in families:
        ps = fam_to_panels[fam]
        b_macro_by_fam[fam] = float(
            np.mean([
                heldout["B_pdf_orig"][res][t][p]["nll_u_per_dof"]
                for p in ps
                for res, _ in RESIDUALS
                for t in TIMESTEPS
                if p in heldout["B_pdf_orig"][res][t]
            ])
        )

    for mn in model_names:
        summary[mn] = {}
        fam_macro = {fam: {k: [] for k in ("nll_u", "ms_u", "cov95_u", "cov95_clean", "abs_bias")} for fam in families}

        for res, _ in RESIDUALS:
            summary[mn][res] = {}
            for t in TIMESTEPS:
                d_rt = heldout[mn][res][t]
                for fam in families:
                    for p in fam_to_panels[fam]:
                        if p in d_rt:
                            fam_macro[fam]["nll_u"].append(d_rt[p]["nll_u_per_dof"])
                            fam_macro[fam]["ms_u"].append(d_rt[p]["mean_sq_mahalanobis_u_per_dof"])
                            fam_macro[fam]["cov95_u"].append(d_rt[p]["cov95_u"])
                            if np.isfinite(d_rt[p]["cov95_clean"]):
                                fam_macro[fam]["cov95_clean"].append(d_rt[p]["cov95_clean"])
                            fam_macro[fam]["abs_bias"].append(d_rt[p]["abs_bias"])

                summary[mn][res][str(t)] = {
                    "nll_u_per_dof": bootstrap_ci(family_agg({p: d_rt[p]["nll_u_per_dof"] for p in d_rt}), rng),
                    "mean_sq_mahalanobis_u_per_dof": bootstrap_ci(family_agg({p: d_rt[p]["mean_sq_mahalanobis_u_per_dof"] for p in d_rt}), rng),
                    "cov95_u": bootstrap_ci(family_agg({p: d_rt[p]["cov95_u"] for p in d_rt}), rng),
                    "mean_sq_mahalanobis_clean_per_dof": bootstrap_ci(family_agg({p: d_rt[p]["mean_sq_mahalanobis_clean_per_dof"] for p in d_rt}), rng),
                    "cov95_clean": bootstrap_ci(family_agg({p: d_rt[p]["cov95_clean"] for p in d_rt}), rng),
                    "abs_bias": bootstrap_ci(family_agg({p: d_rt[p]["abs_bias"] for p in d_rt}), rng),
                }

        macro[mn] = {
            "nll_u_per_dof": bootstrap_ci([np.mean(fam_macro[f]["nll_u"]) for f in families], rng),
            "mean_sq_mahalanobis_u_per_dof": bootstrap_ci([np.mean(fam_macro[f]["ms_u"]) for f in families], rng),
            "cov95_u": bootstrap_ci([np.mean(fam_macro[f]["cov95_u"]) for f in families], rng),
            "cov95_clean": bootstrap_ci([np.mean(fam_macro[f]["cov95_clean"]) for f in families if fam_macro[f]["cov95_clean"]], rng),
            "abs_bias": bootstrap_ci([np.mean(fam_macro[f]["abs_bias"]) for f in families], rng),
        }
        m_macro_by_fam = np.array([np.mean(fam_macro[f]["nll_u"]) for f in families])
        b_arr = np.array([b_macro_by_fam[f] for f in families])
        paired_vs_B[mn] = bootstrap_ci(m_macro_by_fam - b_arr, rng)

    moment_export = {}
    for res, dim in RESIDUALS:
        moment_export[res] = {}
        for t in TIMESTEPS:
            mm = full_moments[res][t]
            moment_export[res][str(t)] = {
                "n": mm["n"],
                "mu_r": mm["mu_r"].tolist(),
                "bias": mm["bias"].tolist(),
                "sig_r": mm["sig_r"].tolist(),
                "sig_rh": mm["sig_rh"].tolist(),
                "v_cent": mm["v_cent"].tolist(),
                "mse": mm["mse"].tolist(),
                "c_re": mm["c_re"].tolist(),
                "W": mm["W"].tolist(),
                "a": mm["a"].tolist(),
                "v_cond": mm["v_cond"].tolist(),
                "identity_err": mm["id_err"],
            }

    return {
        "model": model_name,
        "panel_to_fold": panel_to_fold,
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
    panel_to_mid, panel_to_family = {}, {}
    for i, m in enumerate(meta):
        if m["calibration"] != "J3_common":
            continue
        pidx = int(m["panel_index"])
        if m["source"] == "recorded_ground_truth":
            rec_by_panel[pidx] = i
            panel_to_mid[pidx] = m["motion_id"]
            panel_to_family[pidx] = source_family(m["motion_id"])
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
    folds, fam_folds = make_family_5fold_splits(panel_to_family, panel_to_mid, seed=SEED)

    d_p0 = extract_residual_arrays(npz, npz, rec_by_panel, p0_by_key, panel_indices, cal)
    d_j3 = extract_residual_arrays(npz, npz, rec_by_panel, j3_by_key, panel_indices, cal)
    d_pidm = extract_residual_arrays(npz, pidm_npz, rec_by_panel, pidm_by_key, panel_indices, cal)

    p0_res = run_cv_for_model("P0", d_p0, folds, panel_indices, panel_to_family, scales, sigma_t, c_orig, c_recal, rng)
    j3_res = run_cv_for_model("Constant_J3", d_j3, folds, panel_indices, panel_to_family, scales, sigma_t, c_orig, c_recal, rng)
    pidm_res = run_cv_for_model("PIDM_J3", d_pidm, folds, panel_indices, panel_to_family, scales, sigma_t, c_orig, c_recal, rng)

    # Save fold-fitted parameters separately for Task 2 frozen-checkpoint gradient diagnostic
    fitted_params_export = {
        "scales": scales,
        "c_orig": c_orig,
        "c_recal": c_recal,
        "sigma_t": {str(t): sigma_t[t] for t in TIMESTEPS},
        "P0": {"panel_to_fold": p0_res["panel_to_fold"], "folds": p0_res["fold_fitted_params"]},
        "Constant_J3": {"panel_to_fold": j3_res["panel_to_fold"], "folds": j3_res["fold_fitted_params"]},
        "PIDM_J3": {"panel_to_fold": pidm_res["panel_to_fold"], "folds": pidm_res["fold_fitted_params"]},
    }
    (OUT_DIR / "cv_fitted_params.json").write_text(json.dumps(fitted_params_export, indent=2) + "\n")

    results = {
        "config": {
            "n_panel_entries": 64,
            "n_unique_motion_ids": len(set(panel_to_mid.values())),
            "n_source_families": len(set(panel_to_family.values())),
            "n_folds": 5,
            "family_fold_sizes": [len(f) for f in fam_folds],
            "panel_fold_sizes": [len(f) for f in folds],
            "c_orig": c_orig,
            "c_recal": c_recal,
            "timesteps": TIMESTEPS,
        },
        "models": {
            "P0": p0_res,
            "Constant_J3": j3_res,
            "PIDM_J3": pidm_res,
        },
    }
    (OUT_DIR / "cv_results.json").write_text(json.dumps(results, indent=2) + "\n")

    with (OUT_DIR / "macro_comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generator", "variance_model", "nll_u_mean", "nll_u_ci_lo", "nll_u_ci_hi", "diff_vs_B", "ms_mahalanobis_u", "cov95_u", "cov95_clean", "abs_bias"])
        for gname, gdata in results["models"].items():
            for mn, ms in gdata["macro_summary"].items():
                diff_b = gdata["macro_nll_diff_vs_B_pdf_orig"][mn]["mean"]
                cov_cl = ms["cov95_clean"]["mean"]
                w.writerow([
                    gname, mn,
                    f"{ms['nll_u_per_dof']['mean']:.6f}",
                    f"{ms['nll_u_per_dof']['ci_low']:.6f}",
                    f"{ms['nll_u_per_dof']['ci_high']:.6f}",
                    f"{diff_b:.6f}",
                    f"{ms['mean_sq_mahalanobis_u_per_dof']['mean']:.4f}",
                    f"{ms['cov95_u']['mean']:.4f}",
                    f"{cov_cl:.4f}" if cov_cl is not None else "NA",
                    f"{ms['abs_bias']['mean']:.5f}",
                ])
    print("Saved corrected CV results (59 source families, 5-fold grouped)")


if __name__ == "__main__":
    main()
