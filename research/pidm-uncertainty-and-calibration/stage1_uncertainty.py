"""Stage 1: Empirical physical estimation uncertainty vs PIDM variance schedule."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRANSFER_DIR = ROOT / "research/physical-likelihood-transfer"
PIDM_DIR = ROOT / "research/pidm-timestep-recovery"
OUT_DIR = Path(__file__).resolve().parent / "results"

PIDM_PROXY_NPZ = Path("/disk4/jaehoon/pidm_timestep_recovery_20261218/pidm_proxy_frame_level.npz")
TIMESTEPS = [0, 4, 9, 19, 29, 39, 49]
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


def compute_1d_stats(err, motion_ids, sigma_j, rng):
    """Compute pooled and motion-level error stats with MSE == var + bias^2 check."""
    err = np.asarray(err, dtype=np.float64)
    motion_ids = np.asarray(motion_ids, dtype=np.int32)
    n_obs = int(len(err))
    if n_obs == 0:
        return {"n_obs": 0, "n_motions": 0}
    bias = float(err.mean())
    var = float(err.var(ddof=0))
    mse = float(np.mean(err * err))
    rmse = float(np.sqrt(mse))
    mse_diff = abs(mse - (var + bias * bias))
    if mse_diff > 1e-10:
        raise AssertionError(f"MSE != var + bias^2: diff={mse_diff}")

    # Motion-level aggregation across source motions
    unique_m = np.unique(motion_ids)
    m_bias, m_var, m_mse, m_rmse = [], [], [], []
    for m in unique_m:
        em = err[motion_ids == m]
        mb = float(em.mean())
        mv = float(em.var(ddof=0))
        mm = float(np.mean(em * em))
        m_bias.append(mb)
        m_var.append(mv)
        m_mse.append(mm)
        m_rmse.append(float(np.sqrt(mm)))

    std_var = float(var / (sigma_j * sigma_j)) if sigma_j is not None else None
    std_mse = float(mse / (sigma_j * sigma_j)) if sigma_j is not None else None
    return {
        "n_obs": n_obs,
        "n_motions": int(len(unique_m)),
        "sigma_j": float(sigma_j) if sigma_j is not None else None,
        "pooled": {
            "bias": bias,
            "variance": var,
            "mse": mse,
            "rmse": rmse,
            "mse_minus_var_plus_bias2": float(mse_diff),
            "standardized_variance": std_var,
            "standardized_mse": std_mse,
        },
        "motion_level": {
            "bias": bootstrap_ci(m_bias, rng),
            "variance": bootstrap_ci(m_var, rng),
            "mse": bootstrap_ci(m_mse, rng),
            "rmse": bootstrap_ci(m_rmse, rng),
            "standardized_variance": bootstrap_ci(
                np.asarray(m_var) / (sigma_j * sigma_j), rng
            )
            if sigma_j is not None
            else None,
        },
    }


def compute_2d_velocity_stats(ex, ez, motion_ids, sigma_j, rng):
    """Compute component-wise + cross-covariance 2D velocity error stats."""
    ex = np.asarray(ex, dtype=np.float64)
    ez = np.asarray(ez, dtype=np.float64)
    motion_ids = np.asarray(motion_ids, dtype=np.int32)
    n_obs = int(len(ex))
    if n_obs == 0:
        return {"n_obs": 0, "n_motions": 0}
    sx = compute_1d_stats(ex, motion_ids, sigma_j, rng)
    sz = compute_1d_stats(ez, motion_ids, sigma_j, rng)

    cov_xz = float(np.mean((ex - ex.mean()) * (ez - ez.mean())))
    std_x = float(ex.std(ddof=0))
    std_z = float(ez.std(ddof=0))
    corr_xz = float(cov_xz / (std_x * std_z)) if (std_x > 0 and std_z > 0) else 0.0
    mean_comp_var = 0.5 * (sx["pooled"]["variance"] + sz["pooled"]["variance"])
    trace_var = sx["pooled"]["variance"] + sz["pooled"]["variance"]
    std_mean_comp_var = (
        float(mean_comp_var / (sigma_j * sigma_j)) if sigma_j is not None else None
    )

    unique_m = np.unique(motion_ids)
    m_mean_comp_var = []
    for m in unique_m:
        sel = motion_ids == m
        mv = 0.5 * (float(ex[sel].var(ddof=0)) + float(ez[sel].var(ddof=0)))
        m_mean_comp_var.append(mv)

    return {
        "n_obs": n_obs,
        "n_motions": int(len(unique_m)),
        "sigma_j": float(sigma_j) if sigma_j is not None else None,
        "vx": sx,
        "vz": sz,
        "cov_vx_vz": cov_xz,
        "corr_vx_vz": corr_xz,
        "pooled_mean_component_variance": float(mean_comp_var),
        "pooled_trace_variance": float(trace_var),
        "standardized_mean_component_variance": std_mean_comp_var,
        "motion_level_standardized_mean_component_variance": bootstrap_ci(
            np.asarray(m_mean_comp_var) / (sigma_j * sigma_j), rng
        )
        if sigma_j is not None
        else None,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    # 1. Load metadata and saved arrays
    cal = json.loads((TRANSFER_DIR / "calibration_parameters.json").read_text())[
        "J3_common_and_native"
    ]
    var_sched = json.loads((PIDM_DIR / "results/variance_schedule.json").read_text())
    c_pidm = float(var_sched["coefficient"])
    schedule_rows = {int(r["timestep"]): r for r in var_sched["schedule"]}

    meta_lines = (TRANSFER_DIR / "per_motion_results.jsonl").read_text().splitlines()
    meta = [json.loads(line) for line in meta_lines]
    npz_f = np.load(TRANSFER_DIR / "frame_level_physical_residuals.npz", allow_pickle=False)
    npz = {k: npz_f[k] for k in ("record_index", "height_m", "pitch_rad", "pitch_residual_rad", "velocity_xz_m_s", "velocity_speed_cm_s", "contact_state", "transition_class", "valid_frame", "valid_velocity")}
    pidm_npz_f = np.load(PIDM_PROXY_NPZ, allow_pickle=False)
    pidm_npz = {k: pidm_npz_f[k] for k in pidm_npz_f.files}

    # Verification Gate 1: Record alignment
    rec_idx = npz["record_index"]
    if not np.array_equal(rec_idx, np.arange(len(meta), dtype=np.int32)):
        raise RuntimeError("record_index does not match per_motion_results.jsonl order")

    # Index recorded_ground_truth (J3_common) by panel_index (0..63)
    rec_by_panel = {}
    ae_by_panel = {}
    p0_by_key = {}
    j3_by_key = {}
    for i, m in enumerate(meta):
        if m["calibration"] != "J3_common":
            continue
        pidx = int(m["panel_index"])
        if m["source"] == "recorded_ground_truth":
            rec_by_panel[pidx] = i
        elif m["source"] == "AE_reconstruction":
            ae_by_panel[pidx] = i
        elif m["source"] == "training_two_call_DDIM" and m["generator_weights"] == "ema":
            key = (pidx, int(m["seed_slot"]), int(m["timestep"]))
            if m["generator_checkpoint"] == "P0":
                p0_by_key[key] = i
            elif m["generator_checkpoint"] == "J3":
                j3_by_key[key] = i

    assert len(rec_by_panel) == 64
    assert len(ae_by_panel) == 64
    assert len(p0_by_key) == 64 * 2 * len(TIMESTEPS)
    assert len(j3_by_key) == 64 * 2 * len(TIMESTEPS)

    pidm_by_key = {}
    for i in range(len(pidm_npz["panel_index"])):
        key = (
            int(pidm_npz["panel_index"][i]),
            int(pidm_npz["seed_slot"][i]),
            int(pidm_npz["timestep"][i]),
        )
        pidm_by_key[key] = i
    assert len(pidm_by_key) == 64 * 2 * len(TIMESTEPS)

    panel_indices = sorted(rec_by_panel.keys())
    assert len(panel_indices) == 64

    # Verification Gate 2: Identical conditioning & units across all matched records
    max_pitch_identity_err = 0.0
    max_speed_unit_err = 0.0
    for pidx in panel_indices:
        ri = rec_by_panel[pidx]
        rvf = npz["valid_frame"][ri]
        rvv = npz["valid_velocity"][ri]
        rcs = npz["contact_state"][ri]
        rtc = npz["transition_class"][ri]

        # Check speed == norm(velocity_xz) * 100 on recorded
        vv_mask = rvf & rvv
        sp_calc = np.linalg.norm(npz["velocity_xz_m_s"][ri][vv_mask], axis=-1) * 100.0
        max_speed_unit_err = max(
            max_speed_unit_err,
            float(np.max(np.abs(sp_calc - npz["velocity_speed_cm_s"][ri][vv_mask]))),
        )

        # Check AE alignment
        ai = ae_by_panel[pidx]
        assert np.array_equal(npz["valid_frame"][ai], rvf)
        assert np.array_equal(npz["valid_velocity"][ai], rvv)
        assert np.array_equal(npz["contact_state"][ai][rvf], rcs[rvf])
        assert np.array_equal(npz["transition_class"][ai][vv_mask], rtc[vv_mask])

        # Check P0, Constant J3, PIDM J3 alignment
        for slot in (0, 1):
            for t in TIMESTEPS:
                key = (pidx, slot, t)
                for src_name, idx_map, src_npz in (
                    ("P0", p0_by_key, npz),
                    ("J3", j3_by_key, npz),
                    ("PIDM", pidm_by_key, pidm_npz),
                ):
                    si = idx_map[key]
                    assert np.array_equal(src_npz["valid_frame"][si], rvf), (src_name, key)
                    assert np.array_equal(src_npz["valid_velocity"][si], rvv), (src_name, key)
                    assert np.array_equal(src_npz["contact_state"][si][rvf], rcs[rvf]), (src_name, key)
                    assert np.array_equal(src_npz["transition_class"][si][vv_mask], rtc[vv_mask]), (
                        src_name,
                        key,
                    )
                    dp_raw = src_npz["pitch_rad"][si][rvf] - npz["pitch_rad"][ri][rvf]
                    dp_res = (
                        src_npz["pitch_residual_rad"][si][rvf]
                        - npz["pitch_residual_rad"][ri][rvf]
                    )
                    max_pitch_identity_err = max(
                        max_pitch_identity_err, float(np.max(np.abs(dp_raw - dp_res)))
                    )

    print(
        f"Verification Gate passed: max_speed_unit_err={max_speed_unit_err:.3e} cm/s, "
        f"max_pitch_identity_err={max_pitch_identity_err:.3e} rad"
    )

    def evaluate_model(key_fn, src_npz, timesteps_list):
        out = {}
        for t in timesteps_list:
            h_err, h_pred, h_rec, h_cs, h_mid = [], [], [], [], []
            p_err, p_pred, p_rec, p_cs, p_mid = [], [], [], [], []
            vx_err, vz_err, v_tc, v_mid = [], [], [], []

            for pidx in panel_indices:
                ri = rec_by_panel[pidx]
                rvf = npz["valid_frame"][ri]
                rvv = npz["valid_velocity"][ri]
                rcs = npz["contact_state"][ri]
                rtc = npz["transition_class"][ri]
                vv_mask = rvf & rvv & (rtc >= 0)

                slots = [None] if t is None else [0, 1]
                for slot in slots:
                    si = key_fn(pidx, slot, t)
                    # Height & pitch
                    eh = (src_npz["height_m"][si][rvf] - npz["height_m"][ri][rvf]).astype(
                        np.float64
                    )
                    ep = (src_npz["pitch_rad"][si][rvf] - npz["pitch_rad"][ri][rvf]).astype(
                        np.float64
                    )
                    h_err.append(eh)
                    h_pred.append(src_npz["height_m"][si][rvf].astype(np.float64))
                    h_rec.append(npz["height_m"][ri][rvf].astype(np.float64))
                    h_cs.append(rcs[rvf])
                    h_mid.append(np.full(eh.shape, pidx, dtype=np.int32))

                    p_err.append(ep)
                    p_pred.append(src_npz["pitch_rad"][si][rvf].astype(np.float64))
                    p_rec.append(npz["pitch_rad"][ri][rvf].astype(np.float64))
                    p_cs.append(rcs[rvf])
                    p_mid.append(np.full(ep.shape, pidx, dtype=np.int32))

                    # Velocity components
                    evx = (
                        src_npz["velocity_xz_m_s"][si][vv_mask, 0]
                        - npz["velocity_xz_m_s"][ri][vv_mask, 0]
                    ).astype(np.float64)
                    evz = (
                        src_npz["velocity_xz_m_s"][si][vv_mask, 1]
                        - npz["velocity_xz_m_s"][ri][vv_mask, 1]
                    ).astype(np.float64)
                    vx_err.append(evx)
                    vz_err.append(evz)
                    v_tc.append(rtc[vv_mask])
                    v_mid.append(np.full(evx.shape, pidx, dtype=np.int32))

            h_err = np.concatenate(h_err)
            h_pred = np.concatenate(h_pred)
            h_cs = np.concatenate(h_cs)
            h_mid = np.concatenate(h_mid)
            p_err = np.concatenate(p_err)
            p_pred = np.concatenate(p_pred)
            p_cs = np.concatenate(p_cs)
            p_mid = np.concatenate(p_mid)
            vx_err = np.concatenate(vx_err)
            vz_err = np.concatenate(vz_err)
            v_tc = np.concatenate(v_tc)
            v_mid = np.concatenate(v_mid)

            t_key = "shared" if t is None else str(t)
            air = h_cs == 0
            contact = h_cs > 0
            flat = (p_cs == 1) | (p_cs == 2)
            other = ~flat

            res_t = {
                "height": {
                    "air": compute_1d_stats(h_err[air], h_mid[air], cal["air_height_sd"], rng),
                    "contact": compute_1d_stats(
                        h_err[contact], h_mid[contact], cal["contact_height_sd"], rng
                    ),
                    "all": compute_1d_stats(h_err, h_mid, None, rng),
                    "marginal_pred_var_air": float(h_pred[air].var(ddof=0)),
                    "marginal_pred_var_contact": float(h_pred[contact].var(ddof=0)),
                },
                "pitch": {
                    "flat": compute_1d_stats(p_err[flat], p_mid[flat], cal["flat_pitch_sd"], rng),
                    "other": compute_1d_stats(
                        p_err[other], p_mid[other], cal["other_pitch_sd"], rng
                    ),
                    "all": compute_1d_stats(p_err, p_mid, None, rng),
                    "marginal_pred_var_flat": float(p_pred[flat].var(ddof=0)),
                    "marginal_pred_var_other": float(p_pred[other].var(ddof=0)),
                },
                "velocity": {
                    "sticking": compute_2d_velocity_stats(
                        vx_err[v_tc == 0],
                        vz_err[v_tc == 0],
                        v_mid[v_tc == 0],
                        cal["stick_speed_sd"],
                        rng,
                    ),
                    "sliding": compute_2d_velocity_stats(
                        vx_err[v_tc == 1],
                        vz_err[v_tc == 1],
                        v_mid[v_tc == 1],
                        cal["slide_speed_sd"],
                        rng,
                    ),
                    "free": compute_2d_velocity_stats(
                        vx_err[v_tc == 2],
                        vz_err[v_tc == 2],
                        v_mid[v_tc == 2],
                        cal["free_speed_sd"],
                        rng,
                    ),
                    "all": compute_2d_velocity_stats(vx_err, vz_err, v_mid, None, rng),
                },
            }
            out[t_key] = res_t
        return out

    results = {
        "verification": {
            "record_alignment_verified": True,
            "identical_conditioning_verified": True,
            "max_speed_unit_err_cm_s": max_speed_unit_err,
            "max_pitch_identity_err_rad": max_pitch_identity_err,
            "mse_equals_var_plus_bias2_tolerance": 1e-10,
            "n_source_motions": 64,
        },
        "calibration_scales_J3_common": cal,
        "pidm_schedule": {
            "c_pidm": c_pidm,
            "timesteps": {
                str(t): {
                    "sigma_t_sq": float(schedule_rows[t]["sigma_k_squared"]),
                    "variance_scale": float(schedule_rows[t]["sigma_k_squared"] / c_pidm),
                }
                for t in TIMESTEPS
            },
        },
        "models": {
            "AE_reconstruction": evaluate_model(lambda p, s, t: ae_by_panel[p], npz, [None]),
            "P0": evaluate_model(lambda p, s, t: p0_by_key[(p, s, t)], npz, TIMESTEPS),
            "Constant_J3": evaluate_model(lambda p, s, t: j3_by_key[(p, s, t)], npz, TIMESTEPS),
            "PIDM_J3": evaluate_model(lambda p, s, t: pidm_by_key[(p, s, t)], pidm_npz, TIMESTEPS),
        },
    }

    out_file = OUT_DIR / "stage1_uncertainty.json"
    out_file.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
