import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

base = Path(__file__).resolve().parent
with open(base / "results" / "task2_frozen_gradients.json") as f:
    data = json.load(f)

timesteps = sorted([int(t) for t in data["by_timestep"].keys()])
arms = [
    ("A_orig", "A: Original forward", "#1f77b4", "-o"),
    ("B_mod_mismatch", "B: Mod mismatch (σ=0.35)", "#ff7f0e", "-s"),
    ("C_sev_mismatch", "C: Sev mismatch (σ=1.25)", "#d62728", "-^"),
    ("D_rev_traj", "D: Reverse trajectory", "#2ca02c", "--d"),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)

# 1. Cosine similarity with D_rev_traj
ax = axes[0, 0]
for key, label, color, fmt in arms:
    vals = [data["by_timestep"][str(t)][key]["cos_with_D"] for t in timesteps]
    ax.plot(timesteps, vals, fmt, color=color, label=label, linewidth=2, markersize=5)
ax.axhline(0.0, color="gray", linestyle=":", linewidth=1)
ax.set_ylabel("Cosine similarity vs D_rev_traj")
ax.set_title("Local Reverse-State Gradient Alignment")
ax.set_ylim(-0.2, 1.08)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.5, loc="lower right")

# 2. Cosine similarity with 5-step E2E differentiable sampling gradient
ax = axes[0, 1]
for key, label, color, fmt in arms:
    vals = [data["by_timestep"][str(t)][key]["cos_with_e2e_5step"] for t in timesteps]
    ax.plot(timesteps, vals, fmt, color=color, label=label, linewidth=2, markersize=5)
ax.axhline(0.0, color="gray", linestyle=":", linewidth=1)
ax.set_ylabel("Cosine similarity vs 5-step E2E")
ax.set_title("End-to-End Differentiable Sampling Alignment")
ax.set_ylim(-0.85, 1.08)
ax.grid(True, alpha=0.3)

# 3. Unit-norm directional derivative of held-out reverse PDE energy
ax = axes[1, 0]
for key, label, color, fmt in arms:
    vals = [data["by_timestep"][str(t)][key]["dir_deriv_ho_energy_unit"] for t in timesteps]
    ax.plot(timesteps, vals, fmt, color=color, label=label, linewidth=2, markersize=5)
ax.axhline(0.0, color="gray", linestyle=":", linewidth=1)
ax.set_xlabel("Diffusion timestep t")
ax.set_ylabel("Unit-norm directional derivative")
ax.set_title("Held-Out Reverse Energy Descent Rate (Equal-Norm)")
ax.grid(True, alpha=0.3)

# 4. Raw physics gradient norm (log scale)
ax = axes[1, 1]
for key, label, color, fmt in arms:
    vals = [data["by_timestep"][str(t)][key]["grad_norm"] for t in timesteps]
    ax.semilogy(timesteps, vals, fmt, color=color, label=label, linewidth=2, markersize=5)
ax.set_xlabel("Diffusion timestep t")
ax.set_ylabel("||∇_θ L_phys||_2 (log scale)")
ax.set_title("Raw Physics Gradient Norm")
ax.grid(True, alpha=0.3, which="both")

fig.suptitle("Task 2: Frozen-Checkpoint Physics Gradient Alignment Across Mismatch Levels (PIDM-ME)", fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.96])
out_path = base / "results" / "task2_gradient_alignment.png"
fig.savefig(out_path, dpi=180)
print(f"Saved {out_path}")
