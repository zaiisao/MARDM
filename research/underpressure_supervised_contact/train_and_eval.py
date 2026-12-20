"""Controlled UnderPressure partially supervised posterior calibration experiment.

Arms (all using deterministic SMPL mean geometry and frozen velocity parameters):
  A_baseline:      Existing Config C likelihood params, uniform prior, no training.
  B_supervised:    Train 6 height/pitch params via exact L_sup = log Z - log Z_C (uniform prior).
  C_learned_prior: BLOCKED — UnderPressure lacks text captions; documented without fabricating captions.
  D_unsupervised:  Matched continuation control training 6 height/pitch params via unsupervised -log Z/f.

Checkpoints saved to /disk3/jaehoon/underpressure_supervised_20261220/.
"""

import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, f1_score, log_loss, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.foot_contact.chain import chain_log_partition_forward, exact_edge_marginals
from models.foot_contact.geometry import FPS, foot_frame, flat_ankle_to_toe_angle, support_point_positions
from models.foot_contact.likelihood import PhysicalObservationLikelihood
from research.fixed_geometry_contact.models_abc import ContactModelABC, load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import CKPT_DIR as C_CKPT_DIR, SEEDS
from research.underpressure_supervised_contact.supervised_loss import partial_supervised_nll

DATA_PATH = Path("/disk3/jaehoon/underpressure_supervised_20261220/dataset_20hz.pt")
CKPT_OUT = Path("/disk3/jaehoon/underpressure_supervised_20261220")
EXP_DIR = ROOT / "research" / "underpressure_supervised_contact"
RES_DIR = EXP_DIR / "results"
FIG_DIR = EXP_DIR / "figures"

VEL_PARAM_NAMES = ("raw_stick_sd", "raw_slide_increment", "raw_free_increment")
N_STEPS = 300
BATCH_SIZE = 32
LR = 2e-2


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_initial_lik(seed, device):
    """Extract the 9 likelihood parameters directly from the saved Config C Stage I checkpoint."""
    ck = torch.load(C_CKPT_DIR / f"C_det_smpl_mean_seed{seed}.pt", map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    lik = PhysicalObservationLikelihood().to(device)
    lik_sd = {k.replace("compatibility.", ""): v for k, v in sd.items() if k.startswith("compatibility.")}
    if len(lik_sd) == 9:
        lik.load_state_dict(lik_sd, strict=True)
    else:
        # Fallback if parameters sit at root level
        root_sd = {k: v for k, v in sd.items() if k in dict(lik.named_parameters())}
        assert len(root_sd) == 9, f"Expected 9 likelihood params, got {len(root_sd)}"
        lik.load_state_dict(root_sd, strict=True)
    return lik


def stack_batch(windows, idxs, device):
    ank = torch.stack([windows[i]["ankle"] for i in idxs]).to(device)
    toe = torch.stack([windows[i]["toe"] for i in idxs]).to(device)
    sides = torch.tensor([windows[i]["side"] for i in idxs], dtype=torch.long, device=device)
    lens = torch.tensor([windows[i]["len"] for i in idxs], dtype=torch.long, device=device)
    mask = torch.stack([windows[i]["mask"] for i in idxs]).to(device)
    cat = torch.stack([windows[i]["cat"] for i in idxs]).to(device)
    front = torch.stack([windows[i]["front"] for i in idxs]).to(device)
    back = torch.stack([windows[i]["back"] for i in idxs]).to(device)
    return ank, toe, sides, lens, mask, cat, front, back


def uniform_prior(B, T, device):
    init_lp = torch.full((B, 7), -np.log(7.0), device=device)
    edge_lp = torch.full((B, T - 1, 7, 7), -np.log(7.0), device=device)
    return init_lp, edge_lp


def train_arm(arm, train_wins, smpl_mean, seed, device):
    """Train Arm B (supervised L_sup) or Arm D (unsupervised -logZ/f) with frozen velocity params."""
    seed_all(seed + (5000 if arm == "B_supervised" else 9000))
    lik = load_initial_lik(seed, device)
    for n, p in lik.named_parameters():
        p.requires_grad_(n not in VEL_PARAM_NAMES)
    init_vel = {n: p.detach().clone() for n, p in lik.named_parameters() if n in VEL_PARAM_NAMES}
    opt = torch.optim.Adam([p for p in lik.parameters() if p.requires_grad], lr=LR)

    rng = np.random.default_rng(seed + 123)
    losses = []
    lik.train()
    for step in range(N_STEPS):
        idxs = rng.choice(len(train_wins), size=BATCH_SIZE, replace=False).tolist()
        ank, toe, sides, lens, mask, _, _, _ = stack_batch(train_wins, idxs, device)
        B, T = ank.shape[:2]
        g = smpl_mean[sides].to(device)
        f_ll, e_ll = lik.compatibility(ank, toe, g, lens)
        u_init, u_edge = uniform_prior(B, T, device)
        if arm == "B_supervised":
            loss, _ = partial_supervised_nll(u_init, f_ll, u_edge + e_ll, mask, lens, reduction="per_frame")
        elif arm == "D_unsupervised":
            log_z = chain_log_partition_forward(u_init, f_ll, u_edge + e_ll, lens)
            loss = -log_z.sum() / lens.float().sum().clamp_min(1.0)
        else:
            raise ValueError(arm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in lik.parameters() if p.requires_grad], 5.0)
        opt.step()
        losses.append(float(loss.item()))

    # Verify frozen velocity params remained bit-for-bit identical
    for n, p in lik.named_parameters():
        if n in VEL_PARAM_NAMES:
            assert torch.equal(p.detach(), init_vel[n]), f"Velocity param {n} changed!"
    lik.eval()
    return lik, losses


def evaluate_on_split(lik, windows, smpl_mean, device):
    """Evaluate binary loading, regional contact, compat prob mass, and transition stats on a split."""
    lik.eval()
    y_bin, p_bin = [], []
    y_reg, p_reg = [], []  # 0=unloaded, 1=flat, 2=anterior (on unambiguous frames)
    compat_mass_all = []
    on_errs, off_errs = [], []
    sw_rates, ents = [], []
    agg_xi = np.zeros((7, 7), dtype=np.float64)
    subj_metrics = {}
    bins_prob, bins_true = [], []

    with torch.no_grad():
        for start in range(0, len(windows), 64):
            idxs = list(range(start, min(start + 64, len(windows))))
            ank, toe, sides, lens, mask, cat, front, back = stack_batch(windows, idxs, device)
            B, T = ank.shape[:2]
            g = smpl_mean[sides].to(device)
            f_ll, e_ll = lik.compatibility(ank, toe, g, lens)
            u_init, u_edge = uniform_prior(B, T, device)
            gamma, xi = exact_edge_marginals(u_init, f_ll, u_edge + e_ll, lens)

            # Annotation-compatible posterior mass
            cmass = (gamma * mask.float()).sum(dim=-1)  # [B, T]
            compat_mass_all.append(cmass.cpu().numpy().ravel())

            p_load = (1.0 - gamma[:, :, 0]).clamp(1e-6, 1.0 - 1e-6).cpu().numpy()
            p_flat = gamma[:, :, 1:3].sum(dim=-1).cpu().numpy()
            p_ant = gamma[:, :, 3:7].sum(dim=-1).cpu().numpy()
            p_air = gamma[:, :, 0].cpu().numpy()
            cat_np = cat.cpu().numpy()
            # Binary ground truth: confirmed loaded (flat|ant|heel) vs confirmed unloaded (0); exclude ambiguous (4)
            gt_load = (front | back).cpu().numpy().astype(np.int32)
            def_bin = (cat_np != 4)
            y_bin.append(gt_load[def_bin])
            p_bin.append(p_load[def_bin])

            # Regional 3-class: 0=unloaded_conf, 1=flat, 2=anterior_only
            def_reg = (cat_np == 0) | (cat_np == 1) | (cat_np == 2)
            if def_reg.any():
                y_reg.append(cat_np[def_reg])
                probs3 = np.stack([p_air[def_reg], p_flat[def_reg], p_ant[def_reg]], axis=-1)
                p_reg.append(probs3.argmax(axis=-1))

            # Per-window transition/timing metrics & per-subject tracking
            g_np = gamma.cpu().numpy()
            xi_np = xi.cpu().numpy()
            agg_xi += xi_np.sum(axis=(0, 1))
            for bi, wi in enumerate(idxs):
                sj = windows[wi]["subject"]
                pred_map = g_np[bi].argmax(axis=-1)
                sw = float((pred_map[1:] != pred_map[:-1]).mean())
                ent = float(-(g_np[bi] * np.log(np.clip(g_np[bi], 1e-12, 1.0))).sum(axis=-1).mean())
                sw_rates.append(sw); ents.append(ent)

                # Onset/offset timing error (closest predicted transition to each GT transition)
                gt_b = gt_load[bi]
                pr_b = (p_load[bi] >= 0.5).astype(np.int32)
                gt_on = np.where((gt_b[1:] == 1) & (gt_b[:-1] == 0))[0]
                pr_on = np.where((pr_b[1:] == 1) & (pr_b[:-1] == 0))[0]
                if len(gt_on) and len(pr_on):
                    on_errs.extend([float(np.min(np.abs(pr_on - t0)) / FPS) for t0 in gt_on])
                gt_off = np.where((gt_b[1:] == 0) & (gt_b[:-1] == 1))[0]
                pr_off = np.where((pr_b[1:] == 0) & (pr_b[:-1] == 1))[0]
                if len(gt_off) and len(pr_off):
                    off_errs.extend([float(np.min(np.abs(pr_off - t0)) / FPS) for t0 in gt_off])

                if sj not in subj_metrics:
                    subj_metrics[sj] = {"yb": [], "pb": [], "cm": []}
                mb = def_bin[bi]
                subj_metrics[sj]["yb"].append(gt_load[bi][mb])
                subj_metrics[sj]["pb"].append(p_load[bi][mb])
                subj_metrics[sj]["cm"].append(cmass[bi].cpu().numpy())

    yb = np.concatenate(y_bin)
    pb = np.concatenate(p_bin)
    yh = (pb >= 0.5).astype(np.int32)
    yr = np.concatenate(y_reg)
    pr = np.concatenate(p_reg)
    # Confusion matrix 3x3
    cm_reg = np.zeros((3, 3), dtype=int)
    for a, b in zip(yr, pr):
        cm_reg[a, b] += 1
    cm_bin = np.zeros((2, 2), dtype=int)
    for a, b in zip(yb, yh):
        cm_bin[a, b] += 1

    # 10-bin calibration curve
    edges = np.linspace(0, 1, 11)
    cal = []
    for k in range(10):
        mk = (pb >= edges[k]) & (pb < (edges[k + 1] if k < 9 else 1.01))
        if mk.any():
            cal.append({"bin_mid": float(0.5 * (edges[k] + edges[k + 1])),
                        "mean_pred": float(pb[mk].mean()), "emp_freq": float(yb[mk].mean()), "n": int(mk.sum())})

    # Subject-level summary
    per_subj = {}
    for sj, d in subj_metrics.items():
        ys, ps = np.concatenate(d["yb"]), np.concatenate(d["pb"])
        yhs = (ps >= 0.5).astype(np.int32)
        per_subj[sj] = {
            "f1": float(f1_score(ys, yhs, zero_division=0)),
            "bal_acc": float(balanced_accuracy_score(ys, yhs)),
            "brier": float(brier_score_loss(ys, ps)),
            "nll": float(log_loss(ys, ps, labels=[0, 1])),
            "compat_mass": float(np.concatenate(d["cm"]).mean()),
        }

    m_star = (agg_xi / np.maximum(agg_xi.sum(axis=1, keepdims=True), 1e-30)).tolist()
    prev = float(yb.mean())
    maj_f1 = float(f1_score(yb, np.ones_like(yb)))
    return {
        "loading": {
            "prevalence": prev,
            "majority_always_loaded_f1": maj_f1,
            "precision": float(precision_score(yb, yh, zero_division=0)),
            "recall": float(recall_score(yb, yh, zero_division=0)),
            "f1": float(f1_score(yb, yh, zero_division=0)),
            "balanced_acc": float(balanced_accuracy_score(yb, yh)),
            "brier": float(brier_score_loss(yb, pb)),
            "nll": float(log_loss(yb, pb, labels=[0, 1])),
            "confusion_2x2": cm_bin.tolist(),
            "onset_mae_sec": float(np.mean(on_errs)) if on_errs else -1.0,
            "offset_mae_sec": float(np.mean(off_errs)) if off_errs else -1.0,
            "calibration_bins": cal,
        },
        "regional_3class": {
            "macro_f1": float(f1_score(yr, pr, labels=[0, 1, 2], average="macro", zero_division=0)),
            "per_class_f1": [float(x) for x in f1_score(yr, pr, labels=[0, 1, 2], average=None, zero_division=0)],
            "confusion_3x3": cm_reg.tolist(),
            "compat_posterior_mass": float(np.concatenate(compat_mass_all).mean()),
        },
        "transitions": {
            "switch_rate_per_trans": float(np.mean(sw_rates)),
            "posterior_entropy": float(np.mean(ents)),
            "m_star_row_norm": m_star,
        },
        "per_subject": per_subj,
    }


def make_figures(results, lik_a, lik_b, lik_d, test_level, smpl_mean, device):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Synchronized pressure & motion visualization (pick S8 WalkForwardsNormal)
    w_pick = next((w for w in test_level if w["subject"] == "S8" and "WalkForwardsNormal" in w["sequence"]), test_level[0])
    ank = w_pick["ankle"].unsqueeze(0).to(device)
    toe = w_pick["toe"].unsqueeze(0).to(device)
    g = smpl_mean[w_pick["side"]:w_pick["side"] + 1].to(device)
    lens = torch.tensor([w_pick["len"]], dtype=torch.long, device=device)
    with torch.no_grad():
        pts = support_point_positions(ank, toe, g)[0].cpu().numpy()
        _, _, _, pitch = foot_frame(ank, toe)
        rel_pit = (pitch[0, :, 0] - flat_ankle_to_toe_angle(g)[0]).cpu().numpy()
        vel = np.linalg.norm((pts[1:, 1, [0, 2]] - pts[:-1, 1, [0, 2]]) * FPS, axis=-1)
        vel = np.concatenate([[vel[0]], vel])
        ui, ue = uniform_prior(1, w_pick["len"], device)
        fa, ea = lik_a.compatibility(ank, toe, g, lens)
        ga, _ = exact_edge_marginals(ui, fa, ue + ea, lens)
        fb, eb = lik_b.compatibility(ank, toe, g, lens)
        gb, _ = exact_edge_marginals(ui, fb, ue + eb, lens)
    t = np.arange(w_pick["len"]) / FPS
    fig, axes = plt.subplots(4, 1, figsize=(11, 8.2), sharex=True)
    axes[0].plot(t, w_pick["bw"].numpy(), "k-", lw=1.4, label="Total force (BW)")
    axes[0].fill_between(t, 0, w_pick["front"].numpy() * 0.5, alpha=0.25, color="#1f77b4", label="Front contact")
    axes[0].fill_between(t, 0.5, 0.5 + w_pick["back"].numpy() * 0.5, alpha=0.25, color="#ff7f0e", label="Heel contact")
    axes[0].set_ylabel("Force (BW)"); axes[0].legend(fontsize=7.5, ncol=3, frameon=False); axes[0].grid(alpha=0.25)
    axes[0].set_title(f"Synchronized UnderPressure Sequence ({w_pick['subject']} {w_pick['sequence']}, side={w_pick['side']})")

    axes[1].plot(t, pts[:, 1, 1] * 1000.0, color="#2ca02c", lw=1.4, label="Pad height (mm)")
    axes[1].axhline(0, color="k", ls=":", lw=0.8)
    ax1b = axes[1].twinx()
    ax1b.plot(t, rel_pit, color="#d62728", lw=1.2, alpha=0.8, label="Rel pitch (rad)")
    axes[1].set_ylabel("Height (mm)"); ax1b.set_ylabel("Pitch (rad)"); axes[1].grid(alpha=0.25)

    axes[2].plot(t, 1.0 - ga[0, :, 0].cpu().numpy(), color="#7f7f7f", ls="--", lw=1.5, label="Arm A P(loaded)")
    axes[2].plot(t, 1.0 - gb[0, :, 0].cpu().numpy(), color="#1f77b4", lw=1.6, label="Arm B P(loaded)")
    axes[2].plot(t, (w_pick["front"] | w_pick["back"]).numpy(), "k:", lw=1.1, label="Measured loaded")
    axes[2].set_ylabel("P(loaded)"); axes[2].legend(fontsize=7.5, ncol=3, frameon=False); axes[2].grid(alpha=0.25)

    axes[3].plot(t, gb[0, :, 1:3].sum(-1).cpu().numpy(), color="#2ca02c", lw=1.4, label="Arm B P(flat)")
    axes[3].plot(t, gb[0, :, 3:7].sum(-1).cpu().numpy(), color="#ff7f0e", lw=1.4, label="Arm B P(anterior)")
    axes[3].plot(t, gb[0, :, 0].cpu().numpy(), color="#9467bd", lw=1.2, label="Arm B P(air)")
    axes[3].set_ylabel("State prob"); axes[3].set_xlabel("Time (s)")
    axes[3].legend(fontsize=7.5, ncol=3, frameon=False); axes[3].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sync_pressure_motion.png", dpi=150)
    plt.close(fig)

    # 2. Calibration curves & 3-class regional confusion matrix (A vs B on held-out S8-S10)
    ra = results["A_baseline"]["seed3407"]["test_level"]
    rb = results["B_supervised"]["seed3407"]["test_level"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect")
    for lbl, rr, col in (("A Baseline", ra, "#7f7f7f"), ("B Supervised", rb, "#1f77b4")):
        cb = rr["loading"]["calibration_bins"]
        axes[0].plot([b["mean_pred"] for b in cb], [b["emp_freq"] for b in cb], "o-", color=col, label=lbl)
    axes[0].set_title("Loading Reliability (S8–S10)"); axes[0].set_xlabel("Mean pred P(loaded)")
    axes[0].set_ylabel("Empirical freq"); axes[0].legend(fontsize=8, frameon=False); axes[0].grid(alpha=0.25)

    names3 = ["UNL", "FLAT", "ANT"]
    for ax, (title, cm) in zip(axes[1:], [("A Baseline (3-class)", ra["regional_3class"]["confusion_3x3"]),
                                          ("B Supervised (3-class)", rb["regional_3class"]["confusion_3x3"])]):
        cm = np.array(cm, dtype=float)
        cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cmn[i, j]*100:.0f}%", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(names3); ax.set_yticklabels(names3)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Measured"); ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_and_calib.png", dpi=150)
    plt.close(fig)

    # 3. Empirical height/pitch vs fitted Gaussian densities (A vs B vs D)
    hs_flat, hs_air, ps_flat, ps_ant = [], [], [], []
    with torch.no_grad():
        for w in test_level[:120]:
            ank = w["ankle"].unsqueeze(0).to(device); toe = w["toe"].unsqueeze(0).to(device)
            g = smpl_mean[w["side"]:w["side"] + 1].to(device)
            pts = support_point_positions(ank, toe, g)[0].cpu().numpy()
            _, _, _, pit = foot_frame(ank, toe)
            rp = (pit[0, :, 0] - flat_ankle_to_toe_angle(g)[0]).cpu().numpy()
            cn = w["cat"].numpy()
            hs_flat.append(pts[cn == 1, 1, 1]); hs_air.append(pts[cn == 0, 1, 1])
            ps_flat.append(rp[cn == 1]); ps_ant.append(rp[cn == 2])
    hf = np.clip(np.concatenate(hs_flat), -0.08, 0.08)
    ha = np.clip(np.concatenate(hs_air), -0.05, 0.25)
    pf = np.clip(np.concatenate(ps_flat), -0.5, 0.5)
    pa = np.clip(np.concatenate(ps_ant), -1.0, 0.3)

    def _gauss(x, mu, sd):
        return (1.0 / (sd * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sd) ** 2)

    sa = {k: float(v.item()) for k, v in lik_a.scales().items()}
    sb = {k: float(v.item()) for k, v in lik_b.scales().items()}
    sd_d = {k: float(v.item()) for k, v in lik_d.scales().items()}
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6))
    xh = np.linspace(-0.08, 0.08, 200)
    axes[0].hist(hf, bins=35, density=True, color="#cccccc", alpha=0.8, label="Empirical flat")
    axes[0].plot(xh, _gauss(xh, 0, sa["contact_height_sd"]), "--", label=f"A (sd={sa['contact_height_sd']*1000:.1f}mm)")
    axes[0].plot(xh, _gauss(xh, 0, sb["contact_height_sd"]), "-", label=f"B (sd={sb['contact_height_sd']*1000:.1f}mm)")
    axes[0].plot(xh, _gauss(xh, 0, sd_d["contact_height_sd"]), ":", label=f"D (sd={sd_d['contact_height_sd']*1000:.1f}mm)")
    axes[0].set_title("Flat Pad Height (m)"); axes[0].legend(fontsize=7, frameon=False); axes[0].grid(alpha=0.25)

    xa = np.linspace(-0.05, 0.25, 200)
    axes[1].hist(ha, bins=35, density=True, color="#cccccc", alpha=0.8, label="Empirical unloaded")
    axes[1].plot(xa, _gauss(xa, sa["air_height_mean"], sa["air_height_sd"]), "--", label="A")
    axes[1].plot(xa, _gauss(xa, sb["air_height_mean"], sb["air_height_sd"]), "-", label="B")
    axes[1].plot(xa, _gauss(xa, sd_d["air_height_mean"], sd_d["air_height_sd"]), ":", label="D")
    axes[1].set_title("Unloaded Pad Height (m)"); axes[1].legend(fontsize=7, frameon=False); axes[1].grid(alpha=0.25)

    xp = np.linspace(-1.0, 0.4, 200)
    axes[2].hist(pa, bins=35, density=True, color="#cccccc", alpha=0.8, label="Empirical anterior")
    axes[2].plot(xp, _gauss(xp, sa["other_pitch_mean"], sa["other_pitch_sd"]), "--", label="A")
    axes[2].plot(xp, _gauss(xp, sb["other_pitch_mean"], sb["other_pitch_sd"]), "-", label="B")
    axes[2].plot(xp, _gauss(xp, sd_d["other_pitch_mean"], sd_d["other_pitch_sd"]), ":", label="D")
    axes[2].set_title("Anterior Foot Pitch (rad)"); axes[2].legend(fontsize=7, frameon=False); axes[2].grid(alpha=0.25)
    fig.suptitle("Empirical UnderPressure Distributions vs. Fitted Likelihoods (Seed 3407)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "likelihood_calibration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
    smpl_mean, _, _, _ = load_smpl_buffers()
    smpl_mean = smpl_mean.to(device)
    train_level = [w for w in data["train"] if not w["is_stairs"]]
    dev_level = [w for w in data["dev"] if not w["is_stairs"]]
    test_level = [w for w in data["test"] if not w["is_stairs"]]
    test_all = data["test"]
    print(f"Loaded level-ground windows: train={len(train_level)} dev={len(dev_level)} test={len(test_level)} (test_all={len(test_all)})", flush=True)

    results = {
        "config": {"n_steps": N_STEPS, "batch_size": BATCH_SIZE, "lr": LR, "seeds": list(SEEDS),
                   "frozen_params": list(VEL_PARAM_NAMES)},
        "C_learned_prior_status": "BLOCKED: UnderPressure dataset has no text captions; captions were NOT fabricated.",
        "A_baseline": {}, "B_supervised": {}, "D_unsupervised": {},
    }
    saved_liks = {}
    for seed in SEEDS:
        lik_a = load_initial_lik(seed, device)
        lik_b, loss_b = train_arm("B_supervised", train_level, smpl_mean, seed, device)
        lik_d, loss_d = train_arm("D_unsupervised", train_level, smpl_mean, seed, device)
        torch.save(lik_b.state_dict(), CKPT_OUT / f"B_supervised_seed{seed}.pt")
        torch.save(lik_d.state_dict(), CKPT_OUT / f"D_unsupervised_seed{seed}.pt")

        for arm_name, lik, loss_hist in (("A_baseline", lik_a, None),
                                         ("B_supervised", lik_b, loss_b),
                                         ("D_unsupervised", lik_d, loss_d)):
            ev_tl = evaluate_on_split(lik, test_level, smpl_mean, device)
            ev_ta = evaluate_on_split(lik, test_all, smpl_mean, device)
            sc = {k: float(v.item()) for k, v in lik.scales().items()}
            results[arm_name][f"seed{seed}"] = {
                "scales": sc,
                "loss_first_last": [loss_hist[0], loss_hist[-1]] if loss_hist else None,
                "test_level": ev_tl,
                "test_all": ev_ta,
            }
            print(f"[{arm_name:14s} s={seed}] binF1={ev_tl['loading']['f1']:.4f} bal={ev_tl['loading']['balanced_acc']:.4f} "
                  f"brier={ev_tl['loading']['brier']:.4f} regF1={ev_tl['regional_3class']['macro_f1']:.4f} "
                  f"cmass={ev_tl['regional_3class']['compat_posterior_mass']:.4f} "
                  f"h_sd={sc['contact_height_sd']*1000:.1f}mm air_m={sc['air_height_mean']*1000:.1f}mm", flush=True)
        if seed == SEEDS[0]:
            saved_liks = (lik_a, lik_b, lik_d)

    (RES_DIR / "experiment_results.json").write_text(json.dumps(results, indent=2) + "\n")
    make_figures(results, saved_liks[0], saved_liks[1], saved_liks[2], test_level, smpl_mean, device)
    print("\n=== UNDERPRESSURE SUPERVISED EXPERIMENT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
