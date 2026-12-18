"""Generate 5-fold CV comparison plots and variance curves."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CV_DIR = Path(__file__).resolve().parent / "results/cv"
TIMESTEPS = [0, 4, 9, 19, 29, 39, 49]


def main():
    d = json.loads((CV_DIR / "cv_results.json").read_text())

    # Plot 1: Macro NLL across generators + Per-timestep NLL on P0
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    models_order = [
        "A_fixed_tol",
        "B_pdf_orig",
        "C_pdf_recal",
        "D_pdf_cv_global",
        "D_pdf_cv_per_res",
        "E_const_iso",
        "F_add_cent_full",
        "G_add_mse_full",
        "H_bias_corr_full",
        "I_affine_full",
    ]
    x = np.arange(len(models_order))
    ax = axes[0]
    for idx_g, (gname, col, mk) in enumerate(
        (("P0", "#1f77b4", "o"), ("Constant_J3", "#ff7f0e", "s"), ("PIDM_J3", "#2ca02c", "^"))
    ):
        ms = d["models"][gname]["macro_summary"]
        means = [ms[m]["nll_u_per_dof"]["mean"] for m in models_order]
        lo = [means[i] - ms[m]["nll_u_per_dof"]["ci_low"] for i, m in enumerate(models_order)]
        hi = [ms[m]["nll_u_per_dof"]["ci_high"] - means[i] for i, m in enumerate(models_order)]
        ax.errorbar(x + (idx_g - 1) * 0.18, means, yerr=[lo, hi], fmt=mk, color=col, capsize=3, label=gname)
    ax.set_xticks(x)
    ax.set_xticklabels(models_order, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Held-out Expected NLL (nats / DOF)")
    ax.set_title("5-Fold Grouped CV: Macro-Averaged Expected NLL")
    ax.legend()
    ax.grid(True, ls=":", alpha=0.5)

    ax = axes[1]
    p0 = d["models"]["P0"]["by_residual_timestep"]
    res_list = list(p0["A_fixed_tol"].keys())
    curve_specs = [
        ("A_fixed_tol", "A: Fixed tol", "k:", 1.8),
        ("B_pdf_orig", "B: PDF orig", "r--", 2.0),
        ("D_pdf_cv_global", "D: PDF CV global", "m--", 1.8),
        ("E_const_iso", "E: Const opt", "c-.", 1.8),
        ("F_add_cent_full", "F: Additive cent (2x2)", "b-", 1.9),
        ("H_bias_corr_full", "H: Bias-corr + cent (2x2)", "g-", 1.9),
        ("I_affine_full", "I: Affine cond (2x2)", "o-", 2.2),
    ]
    for mn, lbl, fmt, lw in curve_specs:
        vals = [np.mean([p0[mn][r][str(t)]["nll_u_per_dof"]["mean"] for r in res_list]) for t in TIMESTEPS]
        ax.plot(TIMESTEPS, vals, fmt, lw=lw, ms=5, label=lbl)
    ax.set_xlabel("Diffusion timestep t")
    ax.set_ylabel("Held-out Expected NLL (nats / DOF)")
    ax.set_title("P0 Per-Timestep Held-Out Expected NLL")
    ax.legend(fontsize=8)
    ax.grid(True, ls=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(CV_DIR / "cv_nll_by_model_and_timestep.png", dpi=160)
    plt.close(fig)

    # Plot 2: Variance schedules (S + V_t) across models on P0
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), sharex=True)
    c_orig = d["config"]["c_orig"]
    c_opt = float(np.mean([f["c_opt_global"] for f in d["models"]["P0"]["fold_fitted_params"]]))
    sig_t = json.loads((Path(__file__).resolve().parents[2] / "research/pidm-timestep-recovery/results/variance_schedule.json").read_text())["schedule"]
    sig_map = {int(r["timestep"]): float(r["sigma_k_squared"]) for r in sig_t}
    cal = json.loads((Path(__file__).resolve().parents[2] / "research/physical-likelihood-transfer/calibration_parameters.json").read_text())["J3_common_and_native"]
    scales = {"height_contact": cal["contact_height_sd"], "pitch_flat": cal["flat_pitch_sd"], "vel_sticking": cal["stick_speed_sd"]}

    mom = d["models"]["P0"]["moments"]
    for ax, (res, title) in zip(axes, [("height_contact", "Contact Height (m^2)"), ("pitch_flat", "Flat Pitch (rad^2)"), ("vel_sticking", "Sticking Vel (m^2/s^2)")]):
        s2 = scales[res] ** 2
        ax.axhline(s2, color="k", ls=":", lw=1.6, label="A: Fixed S_j")
        ax.plot(TIMESTEPS, [s2 * sig_map[t] / c_orig for t in TIMESTEPS], "r--", lw=1.8, label="B: PDF orig")
        ax.plot(TIMESTEPS, [s2 * sig_map[t] / c_opt for t in TIMESTEPS], "m--", lw=1.6, label="D: PDF CV global")
        ax.plot(TIMESTEPS, [s2 + np.mean(np.diag(mom[res][str(t)]["v_cent"])) for t in TIMESTEPS], "b-o", ms=4, lw=1.8, label="F: S_j + V_cent")
        ax.plot(TIMESTEPS, [s2 + np.mean(np.diag(mom[res][str(t)]["v_cond"])) for t in TIMESTEPS], "g-s", ms=4, lw=1.8, label="I: S_j + V_cond")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Diffusion timestep t")
        ax.grid(True, which="both", ls=":", alpha=0.5)
    axes[0].set_ylabel("Predictive Variance")
    axes[2].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(CV_DIR / "cv_variance_curves.png", dpi=160)
    plt.close(fig)
    print("Saved CV plots")


if __name__ == "__main__":
    main()
