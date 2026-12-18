"""Generate distribution overlay plots, training curves, and representative matched videos."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.foot_contact.geometry import FootState, support_point_positions
from models.foot_contact.semantics import support_indices
from utils.motion_process import recover_from_ric

OUT_DIR = Path(__file__).resolve().parent / "results"
EVAL_DIR = Path("/disk4/jaehoon/additive_variance_training_20261218/eval")
TRAIN_LOG = Path("/disk4/jaehoon/additive_variance_training_20261218/J3/training.jsonl")
PIDM_LOG = ROOT / "research/pidm-timestep-recovery/results/training.jsonl"

EDGES = [
    (0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 9),
    (9, 10), (9, 11), (9, 12), (12, 13), (12, 14), (12, 15), (13, 16), (14, 17),
    (16, 18), (17, 19), (18, 20), (19, 21),
]


def project(j):
    return np.stack((j[..., 0] - 0.35 * j[..., 2], j[..., 1] + 0.35 * j[..., 2]), axis=-1)


def plot_overlays(summary):
    models = [
        ("P0", "P0 (data-only)", "#7f7f7f", ":"),
        ("Constant_J3", "Constant J3", "#ff7f0e", "--"),
        ("PIDM_J3", "PIDM J3", "#d62728", "-."),
        ("Additive_J3_step1000", "Additive J3 (step 1000)", "#1f77b4", "-"),
    ]
    arrays = {m: np.load(EVAL_DIR / f"pooled_{m}_teacher.npz") for m, _, _, _ in models}
    cal = summary["Additive_J3_step1000"]["pooled_residual_stats"]["teacher"]

    fig, axes = plt.subplots(1, 5, figsize=(19, 3.8))
    specs = [
        ("contact_height_m", "contact_height", "Contact Height (m)", (-0.12, 0.12)),
        ("flat_pitch_rad", "flat_pitch", "Flat Pitch Residual (rad)", (-0.5, 0.5)),
        ("stick_vx_m_s", "stick_vx", "Sticking Vx (m/s)", (-0.4, 0.4)),
        ("stick_vz_m_s", "stick_vz", "Sticking Vz (m/s)", (-0.4, 0.4)),
    ]

    for ax, (akey, ckey, title, xlim) in zip(axes[:4], specs):
        mu = cal[ckey]["target_mean"]
        sd = cal[ckey]["target_sd"]
        xs = np.linspace(xlim[0], xlim[1], 300)
        pdf = np.exp(-0.5 * ((xs - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        ax.plot(xs, pdf, "k-", lw=2.2, label=f"Target N({mu:.2f}, {sd:.3f}^2)")
        for m, lbl, col, ls in models:
            vals = arrays[m][akey]
            vals = vals[(vals >= xlim[0]) & (vals <= xlim[1])]
            hist, edges = np.histogram(vals, bins=60, range=xlim, density=True)
            ctrs = 0.5 * (edges[:-1] + edges[1:])
            ax.plot(ctrs, hist, ls=ls, color=col, lw=1.7, label=lbl)
        ax.set_title(title)
        ax.set_xlim(xlim)
        ax.grid(True, ls=":", alpha=0.4)
    axes[0].set_ylabel("Density")

    # 5th panel: sticking speed vs target Rayleigh
    ax = axes[4]
    sd_v = cal["stick_vx"]["target_sd"] * 100.0  # cm/s
    xs = np.linspace(0, 60, 300)
    ray = (xs / (sd_v ** 2)) * np.exp(-0.5 * (xs / sd_v) ** 2)
    ax.plot(xs, ray, "k-", lw=2.2, label=f"Target Rayleigh (sd={sd_v:.2f})")
    for m, lbl, col, ls in models:
        vals = arrays[m]["stick_speed_cm_s"]
        vals = vals[vals <= 60.0]
        hist, edges = np.histogram(vals, bins=60, range=(0, 60), density=True)
        ctrs = 0.5 * (edges[:-1] + edges[1:])
        ax.plot(ctrs, hist, ls=ls, color=col, lw=1.7, label=lbl)
    ax.set_title("Sticking Speed (cm/s)")
    ax.set_xlim(0, 60)
    ax.grid(True, ls=":", alpha=0.4)
    axes[4].legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "residual_overlays_teacher_cfg1.png", dpi=160)
    plt.close(fig)


def plot_training_curves():
    def read_log(p):
        rows = [json.loads(l) for l in p.read_text().splitlines()]
        steps = [r["step"] for r in rows]
        a = [r["A"] for r in rows]
        b = [r["B"] for r in rows]
        u_nll = [r["unweighted_physical_nll"] for r in rows]
        gd = [r for r in rows if "gradient_diagnostics" in r]
        g_steps = [r["step"] for r in gd]
        ba = [
            r["gradient_diagnostics"]["term_group_gradients"]["B"]["generator"]["norm"]
            / r["gradient_diagnostics"]["term_group_gradients"]["A"]["generator"]["norm"]
            for r in gd
        ]
        return steps, a, b, u_nll, g_steps, ba

    s_a, a_a, b_a, u_a, gs_a, ba_a = read_log(TRAIN_LOG)
    s_p, a_p, b_p, u_p, gs_p, ba_p = read_log(PIDM_LOG)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    axes[0].plot(s_p, np.convolve(u_p, np.ones(25)/25, mode="same"), "r--", alpha=0.8, label="PIDM J3 (25-step MA)")
    axes[0].plot(s_a, np.convolve(u_a, np.ones(25)/25, mode="same"), "b-", label="Additive J3 (25-step MA)")
    axes[0].set_title("Unweighted Physical NLL (Training)")
    axes[0].set_xlabel("Update step")
    axes[0].legend()
    axes[0].grid(True, ls=":", alpha=0.4)

    axes[1].plot(s_p, np.convolve(a_p, np.ones(25)/25, mode="same"), "r--", alpha=0.8, label="PIDM J3 A_VLB")
    axes[1].plot(s_a, np.convolve(a_a, np.ones(25)/25, mode="same"), "b-", label="Additive J3 A_VLB")
    axes[1].set_title("Diffusion VLB (A)")
    axes[1].set_xlabel("Update step")
    axes[1].legend()
    axes[1].grid(True, ls=":", alpha=0.4)

    axes[2].plot(gs_p, [x * 100 for x in ba_p], "r--o", ms=4, label="PIDM J3 B/A (%)")
    axes[2].plot(gs_a, [x * 100 for x in ba_a], "b-s", ms=4, label="Additive J3 B/A (%)")
    axes[2].set_title("Logged Generator B/A Ratio (%)")
    axes[2].set_xlabel("Update step")
    axes[2].legend()
    axes[2].grid(True, ls=":", alpha=0.4)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_curves.png", dpi=160)
    plt.close(fig)


def render_videos():
    vdir = OUT_DIR / "videos"
    vdir.mkdir(parents=True, exist_ok=True)
    em = np.load("/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_mean.npy")
    es = np.load("/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_std.npy")

    # Render 4 representative panel indices (including historical ab03=39, ab09=167, plus two others)
    selected = {39: "historical_ab03", 167: "historical_ab09"}
    # Find one stationary and one walking/running from per_motion_Additive_J3_step1000.jsonl
    for line in (EVAL_DIR / "per_motion_Additive_J3_step1000.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["condition_mode"] == "teacher_conditioned" and r["seed_slot"] == 0:
            if r["category"] == "stationary" and "stationary" not in selected.values():
                selected[int(r["panel_index"])] = "stationary"
            elif r["category"] == "walking" and "walking" not in selected.values():
                selected[int(r["panel_index"])] = "walking"

    model_tags = [
        ("P0", "P0"),
        ("Constant_J3", "Constant J3"),
        ("PIDM_J3", "PIDM J3"),
        ("Additive_J3_step1000", "Additive J3"),
    ]
    manifest = []
    for path in sorted((EVAL_DIR / "visual_arrays_Additive_J3_step1000").glob("group_*.npz")):
        gname = path.name
        z_by_m = {m: np.load(EVAL_DIR / f"visual_arrays_{m}" / gname) for m, _ in model_tags}
        ref_z = z_by_m["Additive_J3_step1000"]
        for j, idx in enumerate(ref_z["indices"]):
            idx = int(idx)
            if idx not in selected:
                continue
            n = int(ref_z["lengths"][j])
            states = torch.tensor(ref_z["states"][j, :, :n], dtype=torch.long)
            g = torch.tensor(ref_z["geometry"][j]).reshape(2, 6)
            motions, speeds, heights = [], [], []
            for m, _ in model_tags:
                motion = torch.tensor(z_by_m[m]["pred"][j : j + 1, :n] * es + em).float()
                joints = recover_from_ric(motion, 22)[0]
                ankle = joints[:, [7, 8]].transpose(0, 1)
                toe = joints[:, [10, 11]].transpose(0, 1)
                pts = support_point_positions(ankle, toe, g)
                ci = support_indices(states)
                chosen = pts.gather(2, ci[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
                vel = torch.zeros((2, n))
                vel[:, 1:] = torch.linalg.vector_norm(torch.diff(chosen[:, :, (0, 2)], dim=1), dim=-1) * 2000.0
                motions.append(joints.numpy())
                speeds.append(vel.numpy())
                heights.append(chosen[..., 1].numpy() * 100.0)

            proj = [project(x) for x in motions]
            lo = np.concatenate(proj).min((0, 1)) - 0.25
            hi = np.concatenate(proj).max((0, 1)) + 0.25
            fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), dpi=80)
            lines, labels = [], []
            for ax, (_, title) in zip(axes, model_tags):
                ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), title=title)
                ax.set_aspect("equal")
                ax.grid(alpha=0.15)
                lines.append([ax.plot([], [], lw=1.8, color="#35689a")[0] for _ in EDGES])
                labels.append(ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=7, bbox=dict(facecolor="white", alpha=0.8)))
            fig.suptitle(f"Panel {idx} ({selected[idx]}) - Teacher CFG=1")
            fig.tight_layout(rect=(0, 0, 1, 0.93))
            dest = vdir / f"panel_{idx:03d}.mp4"
            writer = FFMpegWriter(fps=20, codec="libx264", bitrate=1400, extra_args=["-pix_fmt", "yuv420p"])
            with writer.saving(fig, str(dest), dpi=80):
                for t in range(n):
                    for mi in range(4):
                        for line, (u, v) in zip(lines[mi], EDGES):
                            line.set_data(proj[mi][t, [u, v], 0], proj[mi][t, [u, v], 1])
                        labels[mi].set_text(
                            "\n".join(
                                f"{side}: {FootState(int(states[k, t])).name}\n{speeds[mi][k, t]:.1f}cm/s {heights[mi][k, t]:.1f}cm"
                                for k, side in enumerate(("L", "R"))
                            )
                        )
                    writer.grab_frame()
            plt.close(fig)
            manifest.append({"file": f"results/videos/{dest.name}", "panel_index": idx, "tag": selected[idx]})
    (vdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Rendered {len(manifest)} videos")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((EVAL_DIR / "evaluation_summary.json").read_text())
    plot_overlays(summary)
    plot_training_curves()
    render_videos()


if __name__ == "__main__":
    main()
