"""Generate plots for the successive-stage uncertainty propagation diagnostic."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"
TIMESTEPS = [0, 4, 9, 19, 29, 39, 49]


def main():
    d = json.loads((RESULTS_DIR / "propagation_results.json").read_text())
    norm = d["normalized_to_t9"]
    prop = d["proportionality_to_ddpm_normalized_t9"]

    # 1. Overlaid normalized uncertainty curves + proportionality ratio
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharex=True)

    curves = [
        ("DDPM_posterior_var", "DDPM posterior var (Sigma_t)", "k--", 2.4),
        ("Stage_A_latent_z0", "Stage A: Latent z0", "o-", 2.2),
        ("Stage_B_ric_xyz_vs_rec", "Stage B: Decoded local xyz (vs rec)", "s-", 1.8),
        ("Stage_B_ric_xyz_vs_ae", "Stage B: Decoded local xyz (vs AE)", "s:", 1.8),
        ("Stage_C_rel_joints_vs_rec", "Stage C: Root-rel joints", "^-", 1.7),
        ("Stage_C_world_joints_vs_rec", "Stage C: World joints", "v-", 1.7),
        ("Stage_C_root_pos_vs_rec", "Stage C: Root translation", "d--", 1.5),
        ("Stage_C_root_yaw_vs_rec", "Stage C: Root yaw (wrapped)", "P--", 1.5),
        ("Stage_D_height_contact", "Stage D: Contact height", "o--", 1.6),
        ("Stage_D_pitch_flat", "Stage D: Flat pitch", "x--", 1.6),
        ("Stage_D_vel_sticking", "Stage D: Sticking velocity", "*--", 1.8),
    ]

    ax = axes[0]
    for key, label, fmt, lw in curves:
        vals = [norm[key][str(t)] for t in TIMESTEPS]
        ax.plot(TIMESTEPS, vals, fmt, lw=lw, ms=5, label=label)
    ax.set_yscale("log")
    ax.set_title("Normalized Error Variance Across Stages (t=9 ref = 1.0)")
    ax.set_xlabel("Diffusion timestep t")
    ax.set_ylabel("Var(t) / Var(t=9)")
    ax.grid(True, which="both", ls=":", alpha=0.5)

    ax = axes[1]
    ax.axhline(1.0, color="k", ls="--", lw=2.0, label="Exact DDPM proportionality (1.0)")
    for key, label, fmt, lw in curves[1:]:
        vals = [prop[key][str(t)] for t in TIMESTEPS]
        ax.plot(TIMESTEPS, vals, fmt, lw=lw, ms=5, label=label)
    ax.set_yscale("log")
    ax.set_title("Proportionality to DDPM Posterior Variance (t=9 ref = 1.0)")
    ax.set_xlabel("Diffusion timestep t")
    ax.set_ylabel("(Var(t) / Sigma_t) / (Var(9) / Sigma_9)")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "propagation_normalized_stages.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Separate Stage D physical observation curves + temporal support-point covariance
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
    ax = axes[0]
    phys_curves = [
        ("Stage_D_height_air", "Height (air)"),
        ("Stage_D_height_contact", "Height (contact)"),
        ("Stage_D_pitch_flat", "Pitch (flat)"),
        ("Stage_D_vel_sticking", "Velocity (sticking)"),
        ("Stage_D_vel_free", "Velocity (free)"),
    ]
    ax.plot(TIMESTEPS, [norm["DDPM_posterior_var"][str(t)] for t in TIMESTEPS], "k--", lw=2.0, label="DDPM Sigma_t")
    for key, label in phys_curves:
        ax.plot(TIMESTEPS, [norm[key][str(t)] for t in TIMESTEPS], "o-", lw=1.7, label=label)
    ax.set_yscale("log")
    ax.set_title("Stage D Physical Observations (Normalized to t=9)")
    ax.set_xlabel("Diffusion timestep t")
    ax.set_ylabel("Var(t) / Var(t=9)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", ls=":", alpha=0.5)

    ax = axes[1]
    for cname, label in (("sticking", "Sticking"), ("sliding", "Sliding"), ("free", "Free"), ("all", "All")):
        corrs = [
            d["by_timestep"][str(t)]["stage_D"]["temporal_pos_cov"][cname]["corr_pos_cur_prev"]
            for t in TIMESTEPS
        ]
        ax.plot(TIMESTEPS, corrs, "o-", lw=1.7, label=label)
    ax.set_title("Temporal Correlation of Consecutive Support-Pos Errors")
    ax.set_xlabel("Diffusion timestep t")
    ax.set_ylabel("Corr(e_p(t), e_p(t-1))")
    ax.set_ylim(0.0, 1.02)
    ax.legend(fontsize=8.5)
    ax.grid(True, ls=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "propagation_physical_and_temporal_cov.png", dpi=160)
    plt.close(fig)
    print("Saved propagation plots")


if __name__ == "__main__":
    main()
