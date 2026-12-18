"""Generate plots for Task 2 frozen-checkpoint gradient diagnostic."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GRAD_DIR = Path(__file__).resolve().parent / "results/gradients"
TIMESTEPS = [0, 4, 9, 19, 29, 39, 49]


def main():
    d = json.loads((GRAD_DIR / "frozen_gradient_results.json").read_text())

    # Plot 1: B/A ratio and timestep concentration for P0 and Constant_J3
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    objs = [
        ("A_fixed_S", "A: Fixed S", "k:", 1.8),
        ("B_pdf_orig", "B: PDF orig", "r--", 2.0),
        ("B_pdf_recal", "B: PDF recal", "m--", 1.7),
        ("C_add_cent_iso", "C: Additive (S + V_cent, iso)", "b-o", 2.2),
        ("D_affine", "D: Affine (S + V_cond)", "g-s", 1.9),
    ]

    for row_idx, ckpt in enumerate(("P0", "Constant_J3")):
        ax_r = axes[row_idx, 0]
        ax_c = axes[row_idx, 1]
        for obj, lbl, fmt, lw in objs:
            ratios = [d[ckpt][obj]["by_timestep"][str(t)]["ratio_B_A"]["mean"] for t in TIMESTEPS]
            concs = [d[ckpt][obj]["timestep_concentration"][str(t)] * 100.0 for t in TIMESTEPS]
            ax_r.plot(TIMESTEPS, ratios, fmt, lw=lw, ms=4, label=lbl)
            ax_c.plot(TIMESTEPS, concs, fmt, lw=lw, ms=4, label=lbl)
        ax_r.set_yscale("log")
        ax_r.set_ylabel("B / A gradient norm ratio")
        ax_r.set_title(f"{ckpt}: Physics-to-VLB Gradient Ratio")
        ax_r.grid(True, which="both", ls=":", alpha=0.5)
        ax_c.set_ylabel("Timestep concentration (%)")
        ax_c.set_title(f"{ckpt}: Gradient Norm Concentration Across Timesteps")
        ax_c.grid(True, ls=":", alpha=0.5)
        if row_idx == 0:
            ax_r.legend(fontsize=8)
        if row_idx == 1:
            ax_r.set_xlabel("Diffusion timestep t")
            ax_c.set_xlabel("Diffusion timestep t")

    fig.tight_layout()
    fig.savefig(GRAD_DIR / "grad_ratios_and_concentration.png", dpi=160)
    plt.close(fig)

    # Plot 2: Raw vs Unit-Norm Directional Derivatives at t=29 on P0
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    p0 = d["P0"]
    obj_list = ["A_fixed_S", "B_pdf_orig", "B_pdf_recal", "C_add_cent_iso", "D_affine"]
    metrics = ["stick_err_mse", "root_speed_sq", "rel_foot_speed_sq", "wb_speed_sq"]
    x = np.arange(len(obj_list))
    w = 0.19

    for ax, kind, title in (
        (axes[0], "dir_raw", "P0 (t=29): Raw Descent Directional Derivatives"),
        (axes[1], "dir_unit", "P0 (t=29): Unit-Norm Descent Directional Derivatives"),
    ):
        for i, m in enumerate(metrics):
            vals = [p0[o]["by_timestep"]["29"][kind][m]["mean"] for o in obj_list]
            ax.bar(x + (i - 1.5) * w, vals, width=w, label=m)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(obj_list, rotation=20, ha="right", fontsize=8.5)
        ax.set_title(title)
        ax.set_ylabel("Directional derivative dM/d(eps)")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", ls=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(GRAD_DIR / "directional_derivatives.png", dpi=160)
    plt.close(fig)
    print("Saved Task 2 gradient plots")


if __name__ == "__main__":
    main()
