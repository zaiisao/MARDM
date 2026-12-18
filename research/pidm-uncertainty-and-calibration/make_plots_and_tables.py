"""Generate Stage 1 and Stage 2 plots and summary tables."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PIDM_CAL_INIT = Path("/disk4/jaehoon/pidm_timestep_recovery_20261218/calibration.json")
PIDM_CAL_1000 = Path("/disk4/jaehoon/pidm_timestep_recovery_20261218/gradient_step_1000.json")


def plot_stage1(s1):
    ts = [0, 4, 9, 19, 29, 39, 49]
    sched = [s1["pidm_schedule"]["timesteps"][str(t)]["variance_scale"] for t in ts]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    panels = [
        ("Height", [("height", "air", "Air (state=0)"), ("height", "contact", "Contact (state>0)")]),
        ("Pitch", [("pitch", "flat", "Flat (1,2)"), ("pitch", "other", "Other (0,3-6)")]),
        ("Velocity (2D mean comp.)", [
            ("velocity", "sticking", "Sticking"),
            ("velocity", "sliding", "Sliding"),
            ("velocity", "free", "Free"),
        ]),
    ]

    model_styles = {
        "P0": ("o-", "#1f77b4", "P0 (data-only)"),
        "Constant_J3": ("s--", "#ff7f0e", "Constant J3"),
        "PIDM_J3": ("^:", "#2ca02c", "PIDM J3"),
    }

    for ax, (title, strata) in zip(axes, panels):
        ax.plot(ts, sched, "k-", lw=2.2, label=r"PIDM schedule $\Sigma_t / c_{\mathrm{PIDM}}$")
        for mname, (fmt, col, mlabel) in model_styles.items():
            for idx_s, (obs, strat, slabel) in enumerate(strata):
                vals = []
                for t in ts:
                    d = s1["models"][mname][str(t)][obs][strat]
                    if obs == "velocity":
                        vals.append(d["standardized_mean_component_variance"])
                    else:
                        vals.append(d["pooled"]["standardized_variance"])
                alpha = 1.0 if idx_s == 0 else 0.55
                ax.plot(
                    ts,
                    vals,
                    fmt,
                    color=col,
                    alpha=alpha,
                    lw=1.6,
                    ms=5,
                    label=f"{mlabel} - {slabel}",
                )
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Diffusion timestep t")
        ax.grid(True, which="both", ls=":", alpha=0.5)
    axes[0].set_ylabel(r"Standardized error variance $\mathrm{Var}(e_j)/\sigma_j^2$")
    axes[2].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "stage1_variance_vs_schedule.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: P0 Error Variance vs Marginal Prediction Variance (critical distinction)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True)
    # Height contact, Pitch flat, Velocity sticking (RMSE)
    hc_err = [s1["models"]["P0"][str(t)]["height"]["contact"]["pooled"]["variance"] for t in ts]
    hc_marg = [s1["models"]["P0"][str(t)]["height"]["marginal_pred_var_contact"] for t in ts]
    axes[0].plot(ts, hc_err, "o-", label="Error Var(e)")
    axes[0].plot(ts, hc_marg, "s--", label="Marginal Pred Var(y_hat)")
    axes[0].set_title("P0 Contact Height Variance")
    axes[0].set_ylabel("Variance (m^2)")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].grid(True, ls=":", alpha=0.5)

    pf_err = [s1["models"]["P0"][str(t)]["pitch"]["flat"]["pooled"]["variance"] for t in ts]
    pf_marg = [s1["models"]["P0"][str(t)]["pitch"]["marginal_pred_var_flat"] for t in ts]
    axes[1].plot(ts, pf_err, "o-", label="Error Var(e)")
    axes[1].plot(ts, pf_marg, "s--", label="Marginal Pred Var(y_hat)")
    axes[1].set_title("P0 Flat Pitch Variance")
    axes[1].set_ylabel("Variance (rad^2)")
    axes[1].set_yscale("log")
    axes[1].legend()
    axes[1].grid(True, ls=":", alpha=0.5)

    # Sticking velocity RMSE across models
    for mname, (fmt, col, mlabel) in model_styles.items():
        rmse_v = [
            np.sqrt(s1["models"][mname][str(t)]["velocity"]["sticking"]["pooled_mean_component_variance"])
            * 100.0
            for t in ts
        ]
        axes[2].plot(ts, rmse_v, fmt, color=col, label=mlabel)
    ae_v = (
        np.sqrt(s1["models"]["AE_reconstruction"]["shared"]["velocity"]["sticking"]["pooled_mean_component_variance"])
        * 100.0
    )
    axes[2].axhline(ae_v, color="gray", ls="-.", label=f"AE recon ({ae_v:.1f} cm/s)")
    axes[2].set_title("Sticking Velocity Component SD (cm/s)")
    axes[2].set_ylabel("Component Error SD (cm/s)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, ls=":", alpha=0.5)
    for ax in axes:
        ax.set_xlabel("Diffusion timestep t")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "stage1_error_vs_marginal_and_models.png", dpi=160)
    plt.close(fig)


def plot_stage2(s2):
    cal_init = json.loads(PIDM_CAL_INIT.read_text())
    cal_1000 = json.loads(PIDM_CAL_1000.read_text())
    ts = [0, 4, 9, 19, 24, 29, 39, 44, 49]

    def median_by_t(records, phase_filter=None):
        out = []
        for t in ts:
            vals = [
                r["ratio"]
                for r in records
                if r["timestep"] == t and (phase_filter is None or r["phase"] == phase_filter)
            ]
            out.append(float(np.median(vals)))
        return out

    def norm_by_t(records, key):
        out = []
        for t in ts:
            vals = [r[key] for r in records if r["timestep"] == t]
            out.append(float(np.median(vals)))
        return out

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: B/A ratio at c=1 across perspectives
    ax = axes[0]
    ax.plot(ts, median_by_t(cal_init["records"], "calibration"), "o-", label="Existing calibrate.py (Init, mixed A / fixed B)")
    ax.plot(ts, median_by_t(cal_1000["records"], "calibration"), "o--", alpha=0.7, label="Existing calibrate.py (Step 1000)")
    ax.plot(
        ts,
        median_by_t(s2["initialization"]["perspective_B_matched_timestep"]["records"]),
        "s-",
        label="Perspective B Matched-t (Init, fixed A / fixed B)",
    )
    ax.plot(
        ts,
        median_by_t(s2["step_1000"]["perspective_B_matched_timestep"]["records"]),
        "s--",
        alpha=0.7,
        label="Perspective B Matched-t (Step 1000)",
    )
    ax.axhline(
        s2["initialization"]["perspective_A_actual_training"]["summary"]["ratio_c1_median"],
        color="C2",
        ls="-",
        label="Perspective A Actual Mixed (Init median)",
    )
    ax.axhline(
        s2["step_1000"]["perspective_A_actual_training"]["summary"]["ratio_c1_median"],
        color="C2",
        ls="--",
        label="Perspective A Actual Mixed (Step 1000 median)",
    )
    ax.axhline(
        s2["perspective_C_historical_logs"]["summary"]["ratio_c1_median"],
        color="C4",
        ls=":",
        lw=2,
        label="Perspective C Historical Logs (median)",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Diffusion timestep t")
    ax.set_ylabel("B/A gradient norm ratio at c = 1")
    ax.set_title("B/A Gradient Ratio Comparison (c = 1)")
    ax.legend(fontsize=7.5)
    ax.grid(True, which="both", ls=":", alpha=0.5)

    # Right: A_norm and B_norm(c=1) by timestep in Perspective B vs Perspective A
    ax = axes[1]
    ax.plot(
        ts,
        norm_by_t(s2["initialization"]["perspective_B_matched_timestep"]["records"], "A_norm"),
        "o-",
        label="A norm (Matched-t, Init)",
    )
    ax.plot(
        ts,
        norm_by_t(s2["initialization"]["perspective_B_matched_timestep"]["records"], "B_norm"),
        "s-",
        label="B norm at c=1 (Matched-t, Init)",
    )
    ax.axhline(
        s2["initialization"]["perspective_A_actual_training"]["summary"]["A_norm_median"],
        color="C0",
        ls="--",
        label="A norm (Actual mixed, Init median)",
    )
    ax.axhline(
        s2["initialization"]["perspective_A_actual_training"]["summary"]["B_norm_c1_median"],
        color="C1",
        ls="--",
        label="B norm at c=1 (Actual mixed, Init median)",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Diffusion timestep t")
    ax.set_ylabel("Generator gradient L2 norm")
    ax.set_title("Gradient Norms by Timestep (Why Matched-t Differs)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", ls=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "stage2_gradient_ratios.png", dpi=160)
    plt.close(fig)

    # Build calibration comparison table JSON
    table = [
        {
            "perspective": "Existing calibrate.py (Init: mixed A / fixed B)",
            "A_norm_median": float(np.median([r["A_norm"] for r in cal_init["records"] if r["phase"] == "calibration"])),
            "B_norm_c1_median": float(np.median([r["B_norm"] for r in cal_init["records"] if r["phase"] == "calibration"])),
            "ratio_c1_median": cal_init["median_ratio_c1"],
            "ratio_c1_max": cal_init["max_ratio_c1"],
            "cosine_median": float(np.median([r["cosine"] for r in cal_init["records"] if r["phase"] == "calibration"])),
            "c_median_cand": cal_init["candidates"]["median"],
            "c_max_cand": cal_init["candidates"]["maximum"],
            "c_selected": cal_init["calibrated_coefficient"],
            "criterion": cal_init["criterion"],
        },
        {
            "perspective": "Perspective A: Actual training convention (Init)",
            **{
                k: s2["initialization"]["perspective_A_actual_training"]["summary"][k]
                for k in ("A_norm_median", "B_norm_c1_median", "ratio_c1_median", "ratio_c1_max", "cosine_median", "criterion")
            },
            "c_median_cand": s2["initialization"]["perspective_A_actual_training"]["summary"]["candidates"]["median"],
            "c_max_cand": s2["initialization"]["perspective_A_actual_training"]["summary"]["candidates"]["maximum"],
            "c_selected": s2["initialization"]["perspective_A_actual_training"]["summary"]["selected_coefficient"],
        },
        {
            "perspective": "Perspective A: Actual training convention (Step 1000)",
            **{
                k: s2["step_1000"]["perspective_A_actual_training"]["summary"][k]
                for k in ("A_norm_median", "B_norm_c1_median", "ratio_c1_median", "ratio_c1_max", "cosine_median", "criterion")
            },
            "c_median_cand": s2["step_1000"]["perspective_A_actual_training"]["summary"]["candidates"]["median"],
            "c_max_cand": s2["step_1000"]["perspective_A_actual_training"]["summary"]["candidates"]["maximum"],
            "c_selected": s2["step_1000"]["perspective_A_actual_training"]["summary"]["selected_coefficient"],
        },
        {
            "perspective": "Perspective B: Matched-timestep diagnostic (Init)",
            **{
                k: s2["initialization"]["perspective_B_matched_timestep"]["summary"][k]
                for k in ("A_norm_median", "B_norm_c1_median", "ratio_c1_median", "ratio_c1_max", "cosine_median", "criterion")
            },
            "c_median_cand": s2["initialization"]["perspective_B_matched_timestep"]["summary"]["candidates"]["median"],
            "c_max_cand": s2["initialization"]["perspective_B_matched_timestep"]["summary"]["candidates"]["maximum"],
            "c_selected": s2["initialization"]["perspective_B_matched_timestep"]["summary"]["selected_coefficient"],
        },
        {
            "perspective": "Perspective B: Matched-timestep diagnostic (Step 1000)",
            **{
                k: s2["step_1000"]["perspective_B_matched_timestep"]["summary"][k]
                for k in ("A_norm_median", "B_norm_c1_median", "ratio_c1_median", "ratio_c1_max", "cosine_median", "criterion")
            },
            "c_median_cand": s2["step_1000"]["perspective_B_matched_timestep"]["summary"]["candidates"]["median"],
            "c_max_cand": s2["step_1000"]["perspective_B_matched_timestep"]["summary"]["candidates"]["maximum"],
            "c_selected": s2["step_1000"]["perspective_B_matched_timestep"]["summary"]["selected_coefficient"],
        },
        {
            "perspective": "Perspective C: Historical training logs (Steps 100-1000, c=1 inferred)",
            **{
                k: s2["perspective_C_historical_logs"]["summary"][k]
                for k in ("A_norm_median", "B_norm_c1_median", "ratio_c1_median", "ratio_c1_max", "cosine_median", "criterion")
            },
            "c_median_cand": s2["perspective_C_historical_logs"]["summary"]["candidates"]["median"],
            "c_max_cand": s2["perspective_C_historical_logs"]["summary"]["candidates"]["maximum"],
            "c_selected": s2["perspective_C_historical_logs"]["summary"]["selected_coefficient"],
        },
    ]
    (RESULTS_DIR / "calibration_comparison_table.json").write_text(json.dumps(table, indent=2) + "\n")
    print("Saved plots and calibration_comparison_table.json")


def main():
    s1 = json.loads((RESULTS_DIR / "stage1_uncertainty.json").read_text())
    s2 = json.loads((RESULTS_DIR / "stage2_calibration.json").read_text())
    plot_stage1(s1)
    plot_stage2(s2)


if __name__ == "__main__":
    main()
