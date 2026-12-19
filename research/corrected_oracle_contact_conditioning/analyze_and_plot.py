"""Complete physical adherence, temporal phase-shift, statistical CI, and visualization pipeline
for the corrected oracle contact-conditioning experiment (S2-B, Corrected_P0, Corrected_J3).
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.foot_contact.geometry import FPS, flat_ankle_to_toe_angle, foot_frame, support_point_positions
from models.foot_contact.semantics import STICK, SLIDE, FREE, classify_contact_transitions

ART_ROOT = Path("/disk4/jaehoon/corrected_oracle_artifacts_20261219")
OUT_DIR = ROOT / "research" / "corrected_oracle_contact_conditioning" / "results"
FIG_DIR = ROOT / "research" / "corrected_oracle_contact_conditioning" / "figures"

CKPTS = ("S2-B", "Corrected_P0", "Corrected_J3")
PROMPTS = ("standing", "walking", "running", "jumping", "sliding")
ARMS = ("uncond", "prior", "manual", "shifted", "shuffled")
CFGS = (1.0, 4.5)
LEFT_ANKLE, LEFT_TOE = 7, 10
RIGHT_ANKLE, RIGHT_TOE = 8, 11
FEET_IDX = [7, 8, 10, 11]
SUP_IDS = [1, 1, 1, 1, 1, 2, 2]
GROUND_H = 0.05  # 5 cm geometric grounded threshold (velocity-independent!)


def bootstrap_ci(vals, n_boot=1000, seed=42):
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def paired_ci(a, b, n_boot=1000, seed=42):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() == 0:
        return {"mean_diff": None, "ci95": [None, None], "n": 0}
    d = a[m] - b[m]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return {
        "mean_diff": float(d.mean()),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "n": int(m.sum()),
    }


def extract_observations(world_np, states_bt, geom_np):
    """Extract per-frame height, pitch, and per-edge horizontal velocity using exact production geometry.

    world_np: [N, T, 22, 3]
    states_bt: [N, 2, T] int
    geom_np: [N, 12]
    """
    N, T = world_np.shape[:2]
    tmat = classify_contact_transitions(torch.arange(7)[:, None], torch.arange(7)[None, :]).numpy()
    geom = torch.from_numpy(geom_np.astype(np.float32)).reshape(N, 2, 6)
    wt = torch.from_numpy(world_np.astype(np.float32))

    heights = np.zeros((N, 2, T), dtype=np.float32)
    pitches = np.zeros((N, 2, T), dtype=np.float32)
    vels_cm = np.zeros((N, 2, T - 1), dtype=np.float32)
    vels_xy = np.zeros((N, 2, T - 1, 2), dtype=np.float32)
    tclasses = np.zeros((N, 2, T - 1), dtype=np.int8)
    flat_targets = np.zeros((N, 2), dtype=np.float32)

    with torch.no_grad():
        for side, (ai, ti) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
            ank = wt[:, :, ai]
            toe = wt[:, :, ti]
            g = geom[:, side]
            pts = support_point_positions(ank, toe, g).numpy()  # [N, T, 3, 3]
            _, _, _, pitch = foot_frame(ank, toe)
            pitches[:, side] = pitch.squeeze(-1).numpy()
            flat_targets[:, side] = flat_ankle_to_toe_angle(g).squeeze(-1).numpy()
            for i in range(N):
                st = states_bt[i, side]
                for t in range(T):
                    sp = SUP_IDS[int(st[t])]
                    heights[i, side, t] = pts[i, t, sp, 1]
                for t in range(T - 1):
                    sp = SUP_IDS[int(st[t + 1])]
                    dxy = (pts[i, t + 1, sp, [0, 2]] - pts[i, t, sp, [0, 2]]) * FPS
                    vels_xy[i, side, t] = dxy
                    vels_cm[i, side, t] = float(np.linalg.norm(dxy) * 100.0)
                tclasses[i, side] = tmat[st[:-1], st[1:]]
    return heights, pitches, vels_cm, vels_xy, tclasses, flat_targets


def onset_release_errors(heights, states_bt, thresh=GROUND_H):
    """Mean abs timing error (frames) of grounded onset (air->contact) and release (contact->air)."""
    N, _, T = heights.shape
    onset_errs, release_errs = [], []
    for i in range(N):
        for s in range(2):
            pred_c = heights[i, s] < thresh
            sup_c = states_bt[i, s] > 0
            for is_onset in (True, False):
                p_ev = np.where((~pred_c[:-1] & pred_c[1:]) if is_onset else (pred_c[:-1] & ~pred_c[1:]))[0]
                s_ev = np.where((~sup_c[:-1] & sup_c[1:]) if is_onset else (sup_c[:-1] & ~sup_c[1:]))[0]
                if len(p_ev) > 0 and len(s_ev) > 0:
                    for ev in s_ev:
                        err = float(np.min(np.abs(p_ev - ev)))
                        (onset_errs if is_onset else release_errs).append(err)
    return (
        float(np.mean(onset_errs)) if onset_errs else None,
        float(np.mean(release_errs)) if release_errs else None,
    )


def summarize_arm(world_np, states_bt, geom_np, scales):
    """Compute full adherence + motion preservation metrics for [N, T, 22, 3]."""
    N, T = world_np.shape[:2]
    h, p, vcm, vxy, tc, ft = extract_observations(world_np, states_bt, geom_np)

    contact_m = states_bt > 0
    air_m = states_bt == 0
    flat_m = (states_bt == 1) | (states_bt == 2)
    stick_m = tc == STICK
    slide_m = tc == SLIDE
    free_m = tc == FREE

    # Velocity-independent grounded sticking mask: supplied STICK AND actually h[t+1] < 5cm
    h_edge = h[:, :, 1:]
    grounded_stick_m = stick_m & (h_edge < GROUND_H)
    joint_h_v10 = stick_m & (h_edge < GROUND_H) & (vcm < 10.0)
    joint_h_v20 = stick_m & (h_edge < GROUND_H) & (vcm < 20.0)

    # Per-motion metrics for paired CIs
    pm_stick = [float(vcm[i][stick_m[i]].mean()) if stick_m[i].any() else float("nan") for i in range(N)]
    pm_gstick = [float(vcm[i][grounded_stick_m[i]].mean()) if grounded_stick_m[i].any() else float("nan") for i in range(N)]
    pm_root_spd, pm_root_trv, pm_wb_spd, pm_air_sw = [], [], [], []
    for i in range(N):
        dv = np.diff(world_np[i], axis=0) * FPS
        rs = np.linalg.norm(dv[:, 0, [0, 2]], axis=-1)
        pm_root_spd.append(float(rs.mean()))
        pm_root_trv.append(float((rs / FPS).sum()))
        pm_wb_spd.append(float(np.linalg.norm(dv, axis=-1).mean()))
        am = air_m[i, :, :-1] & air_m[i, :, 1:]
        pm_air_sw.append(float(vcm[i][am].mean() / 100.0) if am.any() else float("nan"))

    on_err, rel_err = onset_release_errors(h, states_bt)

    def _m(arr, mask):
        vals = arr[mask]
        return float(vals.mean()) if len(vals) > 0 else None

    return {
        "n_motions": N,
        "stick_cm_s_mean": _m(vcm, stick_m),
        "stick_cm_s_q50": float(np.median(vcm[stick_m])) if stick_m.any() else None,
        "stick_cm_s_q90": float(np.quantile(vcm[stick_m], 0.90)) if stick_m.any() else None,
        "grounded_stick_cm_s_mean": _m(vcm, grounded_stick_m),
        "slide_cm_s_mean": _m(vcm, slide_m),
        "free_cm_s_mean": _m(vcm, free_m),
        "contact_height_mean_m": _m(h, contact_m),
        "contact_height_std_m": float(h[contact_m].std()) if contact_m.any() else None,
        "air_height_mean_m": _m(h, air_m),
        "flat_pitch_mean_rad": _m(p, flat_m),
        "grounded_adherence_pct": float((h[contact_m] < GROUND_H).mean() * 100.0) if contact_m.any() else None,
        "airborne_adherence_pct": float((h[air_m] >= GROUND_H).mean() * 100.0) if air_m.any() else None,
        "joint_h_v10_pct": float(joint_h_v10.sum() / max(stick_m.sum(), 1) * 100.0) if stick_m.any() else None,
        "joint_h_v20_pct": float(joint_h_v20.sum() / max(stick_m.sum(), 1) * 100.0) if stick_m.any() else None,
        "onset_err_frames": on_err,
        "release_err_frames": rel_err,
        "root_speed_m_s": float(np.mean(pm_root_spd)),
        "root_travel_m": float(np.mean(pm_root_trv)),
        "airborne_swing_m_s": float(np.nanmean(pm_air_sw)) if np.isfinite(pm_air_sw).any() else None,
        "whole_body_speed_m_s": float(np.mean(pm_wb_spd)),
        "pm_stick": pm_stick,
        "pm_gstick": pm_gstick,
        "pm_root_spd": pm_root_spd,
        "pm_wb_spd": pm_wb_spd,
        "pm_air_sw": pm_air_sw,
    }


def phase_shift_corr(h_man, h_shf, expected_shift):
    """Best cross-correlation lag (frames) between mean manual and shifted foot-height curves."""
    a = h_man.mean(axis=0)[0]  # left foot [T]
    b = h_shf.mean(axis=0)[0]
    a = (a - a.mean()) / max(a.std(), 1e-6)
    b = (b - b.mean()) / max(b.std(), 1e-6)
    lags = list(range(-20, 21))
    corrs = [float(np.mean(a * np.roll(b, -lag))) for lag in lags]
    best_i = int(np.argmax(corrs))
    return {
        "expected_shift_frames": int(expected_shift),
        "best_lag_frames": int(lags[best_i]),
        "best_corr": float(corrs[best_i]),
        "corr_at_0": float(corrs[lags.index(0)]),
        "corr_at_expected": float(corrs[lags.index(expected_shift)]) if expected_shift in lags else None,
    }


def norm_pdf(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2.0 * np.pi))


def make_figures(summary, sens_data, scales):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    colors = {"S2-B": "#888888", "Corrected_P0": "#1f77b4", "Corrected_J3": "#d62728"}

    # 1. Layer-by-layer sensitivity (walking, manual - shifted & manual - uncond)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    metrics = [
        ("contact_emb_l2", "Contact\nEmb"),
        ("con_attn_res_l2_mean", "Cross-Attn\nResidual"),
        ("mar_output_l2", "MAR\nOutput"),
        ("diff_x0_t25_l2", "Diff x0\n(t=25)"),
    ]
    x = np.arange(len(metrics))
    w = 0.26
    for ax, comp, title in (
        (axes[0], "uncond", "Sensitivity: Manual vs. Unconditioned"),
        (axes[1], "shifted", "Sensitivity: Manual vs. Shifted (+12f)"),
    ):
        for ci, ck in enumerate(CKPTS):
            d = sens_data[ck]["walking"]["diffs_vs_manual"][comp]
            vals = [d[m] if d[m] is not None else 0.0 for m, _ in metrics]
            ax.bar(x + (ci - 1) * w, vals, w, label=ck, color=colors[ck])
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metrics])
        ax.set_ylabel("Mean L2 difference")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "layer_sensitivity.png", dpi=150)
    plt.close(fig)

    # 2. Physical adherence distributions vs fitted P3 Gaussian (walking, manual arm, CFG=1.0)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ck in CKPTS:
        npz = np.load(ART_ROOT / ck / "walking_cfg1.0.npz")
        world = npz["world_manual"]
        st = npz["states_manual"]
        geom = npz["geom"]
        h, p, vcm, vxy, tc, ft = extract_observations(world, st, geom)
        cm = st > 0
        sm = tc == STICK
        fm = (st == 1) | (st == 2)
        axes[0].hist(h[cm], bins=40, range=(-0.05, 0.25), density=True, histtype="step", lw=1.6, label=ck, color=colors[ck])
        axes[1].hist(p[fm], bins=40, range=(-0.8, 0.8), density=True, histtype="step", lw=1.6, label=ck, color=colors[ck])
        axes[2].hist(vxy[sm].reshape(-1) * 100.0, bins=50, range=(-150, 150), density=True, histtype="step", lw=1.6, label=ck, color=colors[ck])

    xh = np.linspace(-0.05, 0.25, 200)
    axes[0].plot(xh, norm_pdf(xh, 0.0, scales["contact_height_sd"]), "k--", lw=1.4, label=f"Fitted N(0, {scales['contact_height_sd']:.3f})")
    axes[0].set_title("Contact Foot Height (m)")
    axes[0].legend(fontsize=7, frameon=False)

    xp = np.linspace(-0.8, 0.8, 200)
    axes[1].plot(xp, norm_pdf(xp, 0.0, scales["flat_pitch_sd"]), "k--", lw=1.4, label=f"Fitted N(0, {scales['flat_pitch_sd']:.3f})")
    axes[1].set_title("Flat-State Foot Pitch (rad)")
    axes[1].legend(fontsize=7, frameon=False)

    xv = np.linspace(-150, 150, 200)
    axes[2].plot(xv, norm_pdf(xv, 0.0, scales["stick_speed_sd"] * 100.0), "k--", lw=1.4, label=f"Fitted N(0, {scales['stick_speed_sd']*100:.1f} cm/s)")
    axes[2].set_title("STICK Signed Horizontal Vel (cm/s)")
    axes[2].legend(fontsize=7, frameon=False)

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle("Walking — Manual Oracle Adherence vs. Fitted P3 Likelihood (CFG=1.0)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "adherence_distributions_cfg1.0.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Temporal phase-shift plot (walking, manual vs shifted, left foot height & speed)
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.5), sharex=True)
    t_axis = np.arange(100) / FPS
    te_axis = np.arange(99) / FPS
    for ci, ck in enumerate(("Corrected_P0", "Corrected_J3")):
        npz = np.load(ART_ROOT / ck / "walking_cfg1.0.npz")
        hm, _, vm, _, _, _ = extract_observations(npz["world_manual"], npz["states_manual"], npz["geom"])
        hs, _, vs, _, _, _ = extract_observations(npz["world_shifted"], npz["states_shifted"], npz["geom"])
        st_m = npz["manual_states"][0] > 0
        st_s = np.roll(npz["manual_states"][0], int(npz["shift_frames"])) > 0

        ax_h = axes[0, ci]
        ax_h.plot(t_axis, hm.mean(axis=0)[0], color="#1f77b4", lw=1.8, label="manual height")
        ax_h.plot(t_axis, hs.mean(axis=0)[0], color="#ff7f0e", lw=1.8, ls="--", label="shifted (+12f) height")
        ax_h.fill_between(t_axis, 0, 0.02, where=st_m, color="#1f77b4", alpha=0.18, label="manual contact")
        ax_h.fill_between(t_axis, 0.02, 0.04, where=st_s, color="#ff7f0e", alpha=0.18, label="shifted contact")
        ax_h.set_title(f"{ck} — Left Foot Height (m)")
        ax_h.grid(alpha=0.25)
        ax_h.legend(fontsize=7, frameon=False, ncol=2)

        ax_v = axes[1, ci]
        ax_v.plot(te_axis, vm.mean(axis=0)[0], color="#1f77b4", lw=1.8, label="manual speed")
        ax_v.plot(te_axis, vs.mean(axis=0)[0], color="#ff7f0e", lw=1.8, ls="--", label="shifted (+12f) speed")
        ax_v.set_title(f"{ck} — Left Foot Speed (cm/s)")
        ax_v.set_xlabel("Time (s)")
        ax_v.grid(alpha=0.25)
        ax_v.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "temporal_phase_shift.png", dpi=150)
    plt.close(fig)

    # 4. Sticking velocity vs root speed across all 5 prompts (manual arm, CFG=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    markers = {"standing": "o", "walking": "s", "running": "^", "jumping": "D", "sliding": "P"}
    for ck in CKPTS:
        for pr in PROMPTS:
            d = summary["common_manual_eval"][ck][pr]["cfg1.0"]["manual"]
            st_v = d["stick_cm_s_mean"]
            if st_v is None:
                continue
            axes[0].scatter(d["root_speed_m_s"], st_v, color=colors[ck], marker=markers[pr], s=65, alpha=0.9)
            axes[0].annotate(pr[:3], (d["root_speed_m_s"], st_v), fontsize=6, xytext=(3, 2), textcoords="offset points")
            if d["airborne_swing_m_s"] is not None:
                axes[1].scatter(d["airborne_swing_m_s"], st_v, color=colors[ck], marker=markers[pr], s=65, alpha=0.9)
                axes[1].annotate(pr[:3], (d["airborne_swing_m_s"], st_v), fontsize=6, xytext=(3, 2), textcoords="offset points")
    for ck in CKPTS:
        axes[0].scatter([], [], color=colors[ck], label=ck, s=60)
    axes[0].set_xlabel("Root Speed (m/s)")
    axes[0].set_ylabel("Manual-Ref Sticking Speed (cm/s)")
    axes[0].set_title("Sticking vs. Root Speed (CFG=1.0, manual arm)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].set_xlabel("Airborne Swing Speed (m/s)")
    axes[1].set_ylabel("Manual-Ref Sticking Speed (cm/s)")
    axes[1].set_title("Sticking vs. Airborne Swing Speed (CFG=1.0, manual arm)")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "stick_vs_motion_prompts.png", dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sens_data = {ck: json.loads((OUT_DIR / f"layer_sensitivity_{ck}.json").read_text()) for ck in CKPTS}
    manifests = {ck: json.loads((OUT_DIR / f"manifest_{ck}.json").read_text()) for ck in CKPTS}
    scales = manifests["Corrected_P0"]["meta"]["fitted_scales"]

    summary = {
        "fitted_p3_scales": scales,
        "common_manual_eval": {},
        "own_supplied_eval": {},
        "paired_ci_vs_manual": {},
        "phase_shift_analysis": {},
    }
    csv_rows = []

    for ck in CKPTS:
        summary["common_manual_eval"][ck] = {}
        summary["own_supplied_eval"][ck] = {}
        summary["paired_ci_vs_manual"][ck] = {}
        summary["phase_shift_analysis"][ck] = {}

        for pr in PROMPTS:
            summary["common_manual_eval"][ck][pr] = {}
            summary["own_supplied_eval"][ck][pr] = {}
            summary["paired_ci_vs_manual"][ck][pr] = {}
            summary["phase_shift_analysis"][ck][pr] = {}

            for cfg in CFGS:
                ckey = f"cfg{cfg}"
                npz = np.load(ART_ROOT / ck / f"{pr}_cfg{cfg}.npz")
                geom = npz["geom"]
                man_st = np.broadcast_to(npz["manual_states"][None], (geom.shape[0], 2, 100)).copy()
                shift_f = int(npz["shift_frames"])

                common_d = {}
                own_d = {}
                for arm in ARMS:
                    w = npz[f"world_{arm}"]
                    c_res = summarize_arm(w, man_st, geom, scales)
                    common_d[arm] = {k: v for k, v in c_res.items() if not k.startswith("pm_")}
                    if arm == "uncond":
                        own_d[arm] = common_d[arm]
                    else:
                        o_res = summarize_arm(w, npz[f"states_{arm}"], geom, scales)
                        own_d[arm] = {k: v for k, v in o_res.items() if not k.startswith("pm_")}

                    csv_rows.append({
                        "ckpt": ck, "prompt": pr, "cfg": cfg, "arm": arm,
                        "manual_stick_cm_s": c_res["stick_cm_s_mean"],
                        "manual_grounded_stick_cm_s": c_res["grounded_stick_cm_s_mean"],
                        "manual_slide_cm_s": c_res["slide_cm_s_mean"],
                        "own_stick_cm_s": own_d[arm]["stick_cm_s_mean"],
                        "grounded_adh_pct": own_d[arm]["grounded_adherence_pct"],
                        "airborne_adh_pct": own_d[arm]["airborne_adherence_pct"],
                        "joint_h_v10_pct": own_d[arm]["joint_h_v10_pct"],
                        "joint_h_v20_pct": own_d[arm]["joint_h_v20_pct"],
                        "onset_err_f": own_d[arm]["onset_err_frames"],
                        "release_err_f": own_d[arm]["release_err_frames"],
                        "root_speed_m_s": c_res["root_speed_m_s"],
                        "root_travel_m": c_res["root_travel_m"],
                        "airborne_swing_m_s": c_res["airborne_swing_m_s"],
                        "whole_body_speed_m_s": c_res["whole_body_speed_m_s"],
                    })

                    if arm == "manual":
                        ref_pm = c_res

                # Paired 95% CIs (arm - manual) on common manual reference
                ci_d = {}
                for arm in ARMS:
                    if arm == "manual":
                        continue
                    w = npz[f"world_{arm}"]
                    c_res = summarize_arm(w, man_st, geom, scales)
                    ci_d[arm] = {
                        "stick_cm_s": paired_ci(c_res["pm_stick"], ref_pm["pm_stick"]),
                        "root_speed_m_s": paired_ci(c_res["pm_root_spd"], ref_pm["pm_root_spd"]),
                    }
                summary["common_manual_eval"][ck][pr][ckey] = common_d
                summary["own_supplied_eval"][ck][pr][ckey] = own_d
                summary["paired_ci_vs_manual"][ck][pr][ckey] = ci_d

                # Temporal phase-shift cross-correlation on walking/running/jumping
                if pr in ("walking", "running", "jumping"):
                    hm, _, _, _, _, _ = extract_observations(npz["world_manual"], npz["states_manual"], geom)
                    hs, _, _, _, _, _ = extract_observations(npz["world_shifted"], npz["states_shifted"], geom)
                    summary["phase_shift_analysis"][ck][pr][ckey] = phase_shift_corr(hm, hs, shift_f)

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(OUT_DIR / "per_motion_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    make_figures(summary, sens_data, scales)
    print("=== ANALYSIS & PLOTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
