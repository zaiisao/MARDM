"""Stage II exact-marginal contact-prior distillation, prior predictive calibration,
and physical observation calibration overlay plots for all 9 saved A/B/C checkpoints.

Freezes geometry posterior (if present) and physical observation likelihood;
distills only `contact_prior` against detached exact forward-backward marginals
(gamma, xi) via `marginal_distillation_loss` from `models/foot_contact/prior.py`.
Does NOT modify saved Stage I checkpoints.
"""

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import clip
from models.foot_contact.chain import exact_edge_marginals
from models.foot_contact.geometry import FPS, flat_ankle_to_toe_angle, foot_frame, support_point_positions
from models.foot_contact.prior import marginal_distillation_loss
from models.foot_contact.semantics import STICK, classify_contact_transitions
from research.fixed_geometry_contact.models_abc import ContactModelABC, load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import (
    CKPT_DIR, OUT_DIR, MODES, SEEDS,
    compute_feature_stats, load_split_dataset, make_batch, seed_all,
)

FIG_DIR = ROOT / "research" / "fixed_geometry_contact" / "figures"
CANON_SUP_IDS = [1, 1, 1, 1, 1, 2, 2]
DISTILL_STEPS = 150
DISTILL_BATCH = 16
DISTILL_LR = 5e-4


def _sample_markov_paths(init_lp, edge_lp, lengths, n_samples=8, seed=123):
    """Sample discrete paths from [B, 7] init_lp and [B, T-1, 7, 7] edge_lp."""
    gen = torch.Generator(device=init_lp.device).manual_seed(seed)
    B, T_m1 = edge_lp.shape[:2]
    init_p = init_lp.exp().clamp_min(1e-12)
    edge_p = edge_lp.exp().clamp_min(1e-12)
    paths = []
    for _ in range(n_samples):
        s = torch.multinomial(init_p, 1, generator=gen).squeeze(-1)  # [B]
        seq = [s]
        for t in range(T_m1):
            p = edge_p[torch.arange(B, device=init_lp.device), t, s]
            s = torch.multinomial(p, 1, generator=gen).squeeze(-1)
            seq.append(s)
        paths.append(torch.stack(seq, dim=1))  # [B, T]
    return torch.stack(paths, dim=1)  # [B, S, T]


def eval_prior_metrics(model, val_ds, device, n_mc=8):
    """Evaluate deranged-text prior CE and 90% predictive interval coverage (switching freq, grounded frac)."""
    model.eval()
    n = len(val_ds["lens"])
    ce_cor_list, ce_der_list = [], []
    sw_cov, gr_cov = [], []
    sw_mae, gr_mae = [], []

    with torch.no_grad():
        for start in range(0, n, 32):
            idxs = list(range(start, min(start + 32, n)))
            ank, toe, lens, sides, text = make_batch(val_ds, idxs, device)
            B, T = ank.shape[:2]
            text_der = text.roll(2, dims=0)
            if model.mode == "C_det_smpl_mean":
                g = model.smpl_mean[sides]
            else:
                g, _ = model.geometry_encoder(ank, toe, lens, sides)
            f_ll, e_ll = model.compatibility(ank, toe, g, lens)
            init_c, edge_c = model.contact_prior(text, g, sides, T)
            init_d, edge_d = model.contact_prior(text_der, g, sides, T)
            gamma, xi = exact_edge_marginals(init_c, f_ll, edge_c + e_ll, lens)

            valid_t = torch.arange(T, device=device)[None] < lens[:, None]
            valid_e = torch.arange(T - 1, device=device)[None] < (lens[:, None] - 1)
            ce_c = (-(gamma[:, 0] * init_c).sum(-1) - ((xi * edge_c).sum((-1, -2)) * valid_e).sum(-1)) / lens.float()
            ce_d = (-(gamma[:, 0] * init_d).sum(-1) - ((xi * edge_d).sum((-1, -2)) * valid_e).sum(-1)) / lens.float()
            ce_cor_list.append(ce_c.cpu().numpy())
            ce_der_list.append(ce_d.cpu().numpy())

            # Predictive calibration: compare posterior expected stats vs 90% interval from prior samples
            paths = _sample_markov_paths(init_c, edge_c, lens, n_samples=n_mc, seed=100 + start)
            # True posterior MAP path switching & grounded fraction
            post_map = gamma.argmax(-1)
            for bi in range(B):
                L = int(lens[bi].item())
                p_seq = post_map[bi, :L]
                p_sw = float((p_seq[1:] != p_seq[:-1]).float().mean().item())
                p_gr = float((p_seq > 0).float().mean().item())
                s_seq = paths[bi, :, :L]  # [S, L]
                s_sw = (s_seq[:, 1:] != s_seq[:, :-1]).float().mean(dim=1).cpu().numpy()
                s_gr = (s_seq > 0).float().mean(dim=1).cpu().numpy()
                lo_sw, hi_sw = np.quantile(s_sw, [0.05, 0.95])
                lo_gr, hi_gr = np.quantile(s_gr, [0.05, 0.95])
                sw_cov.append(float(lo_sw <= p_sw <= hi_sw))
                gr_cov.append(float(lo_gr <= p_gr <= hi_gr))
                sw_mae.append(float(abs(np.mean(s_sw) - p_sw)))
                gr_mae.append(float(abs(np.mean(s_gr) - p_gr)))

    ce_c_all = np.concatenate(ce_cor_list)
    ce_d_all = np.concatenate(ce_der_list)
    return {
        "prior_ce_correct": float(ce_c_all.mean()),
        "prior_ce_deranged": float(ce_d_all.mean()),
        "text_advantage_deranged_minus_correct": float((ce_d_all - ce_c_all).mean()),
        "switch_freq_90pct_coverage": float(np.mean(sw_cov)),
        "switch_freq_mae": float(np.mean(sw_mae)),
        "grounded_frac_90pct_coverage": float(np.mean(gr_cov)),
        "grounded_frac_mae": float(np.mean(gr_mae)),
    }


def collect_obs_residuals(model, val_ds, device):
    """Collect empirical contact height, flat pitch, and sticking vx/vz for calibration overlay."""
    model.eval()
    sup_ids = torch.tensor(CANON_SUP_IDS, device=device)
    tmat = classify_contact_transitions(torch.arange(7, device=device)[:, None], torch.arange(7, device=device)[None, :])
    heights, pitches, vels = [], [], []
    with torch.no_grad():
        for start in range(0, min(128, len(val_ds["lens"])), 32):
            idxs = list(range(start, min(start + 32, len(val_ds["lens"]))))
            ank, toe, lens, sides, text = make_batch(val_ds, idxs, device)
            B, T = ank.shape[:2]
            g = model.smpl_mean[sides] if model.mode == "C_det_smpl_mean" else model.geometry_encoder(ank, toe, lens, sides)[0]
            f_ll, e_ll = model.compatibility(ank, toe, g, lens)
            init_lp, edge_lp = model.contact_prior(text, g, sides, T)
            gamma, _ = exact_edge_marginals(init_lp, f_ll, edge_lp + e_ll, lens)
            mp = gamma.argmax(-1)
            for bi in range(B):
                L = int(lens[bi].item())
                a_b = ank[bi:bi+1, :L]
                t_b = toe[bi:bi+1, :L]
                g_b = g[bi:bi+1]
                pts = support_point_positions(a_b, t_b, g_b)[0]  # [L, 3, 3]
                pit = foot_frame(a_b, t_b)[3][0, :, 0] - flat_ankle_to_toe_angle(g_b)[0]  # [L]
                st = mp[bi, :L]
                gr = st > 0
                if gr.any():
                    sp = sup_ids[st[gr]]
                    h = pts[gr, sp, 1].cpu().numpy()
                    heights.append(h)
                fl = (st == 1) | (st == 2)
                if fl.any():
                    pitches.append(pit[fl].cpu().numpy())
                if L > 1:
                    tc = tmat[st[:-1], st[1:]]
                    sk = tc == STICK
                    if sk.any():
                        sp_t = sup_ids[st[:-1][sk]]
                        dp = pts[1:][sk, sp_t][:, [0, 2]] - pts[:-1][sk, sp_t][:, [0, 2]]
                        vels.append((dp * FPS).reshape(-1).cpu().numpy())
    # Pull fitted likelihood scales if available
    obs_params = {}
    if hasattr(model, "compatibility"):
        for attr in ("contact_height_mean", "contact_height_sd", "flat_pitch_sd", "stick_speed_sd"):
            v = getattr(model.compatibility, attr, None)
            if v is not None:
                obs_params[attr] = float(v.detach().cpu().item()) if torch.is_tensor(v) else float(v)
    return {
        "heights": np.concatenate(heights) if heights else np.zeros(1),
        "pitches": np.concatenate(pitches) if pitches else np.zeros(1),
        "vels": np.concatenate(vels) if vels else np.zeros(1),
        "obs_params": obs_params,
    }


def distill_one(model, train_ds, feat_mean, feat_sd, device, seed):
    """Freeze teacher posterior/likelihood and distill contact_prior with exact marginals."""
    seed_all(seed + 10000)
    # Snapshot initial teacher parameters to compute detached marginals
    teacher = ContactModelABC(
        model.mode, feat_mean, feat_sd, model.smpl_mean.cpu(), model.smpl_cov.cpu(),
    ).to(device)
    teacher.load_state_dict(model.state_dict(), strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Freeze everything in student except contact_prior
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.contact_prior.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(model.contact_prior.parameters(), lr=DISTILL_LR)

    rng = np.random.default_rng(seed + 20000)
    n_train = len(train_ds["lens"])
    losses = []
    model.train()
    for step in range(DISTILL_STEPS):
        idxs = rng.choice(n_train, size=DISTILL_BATCH, replace=False).tolist()
        ank, toe, lens, sides, text = make_batch(train_ds, idxs, device)
        B, T = ank.shape[:2]
        with torch.no_grad():
            g = teacher.smpl_mean[sides] if teacher.mode == "C_det_smpl_mean" else teacher.geometry_encoder(ank, toe, lens, sides)[0]
            f_ll, e_ll = teacher.compatibility(ank, toe, g, lens)
            t_init, t_edge = teacher.contact_prior(text, g, sides, T)
            gamma, xi = exact_edge_marginals(t_init, f_ll, t_edge + e_ll, lens)
        s_init, s_edge = model.contact_prior(text, g, sides, T)
        loss = marginal_distillation_loss(gamma, xi, s_init, s_edge, lens)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.contact_prior.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
    model.eval()
    return losses[0], losses[-1]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()
    train_ds = load_split_dataset("train.txt", 512, clip_model, device)
    val_ds = load_split_dataset("val.txt", 128, clip_model, device)
    feat_mean, feat_sd = compute_feature_stats(train_ds)
    smpl_mean, smpl_cov, _, _ = load_smpl_buffers()

    distill_results = {"config": {"steps": DISTILL_STEPS, "batch_size": DISTILL_BATCH, "lr": DISTILL_LR}, "models": {}}
    obs_for_plot = {}

    for mode in MODES:
        distill_results["models"][mode] = {}
        for seed in SEEDS:
            ck_path = CKPT_DIR / f"{mode}_seed{seed}.pt"
            model = ContactModelABC(mode, feat_mean, feat_sd, smpl_mean, smpl_cov).to(device)
            model.load_state_dict(torch.load(ck_path, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            model.eval()

            if seed == SEEDS[0]:
                obs_for_plot[mode] = collect_obs_residuals(model, val_ds, device)

            before = eval_prior_metrics(model, val_ds, device)
            l0, l1 = distill_one(model, train_ds, feat_mean, feat_sd, device, seed)
            after = eval_prior_metrics(model, val_ds, device)

            distill_results["models"][mode][f"seed{seed}"] = {
                "loss_first": l0,
                "loss_last": l1,
                "before": before,
                "after": after,
            }
            print(f"[{mode:18s} s={seed}] CE: {before['prior_ce_correct']:.3f}->{after['prior_ce_correct']:.3f} | "
                  f"adv: {before['text_advantage_deranged_minus_correct']:+.4f}->{after['text_advantage_deranged_minus_correct']:+.4f} | "
                  f"sw90: {before['switch_freq_90pct_coverage']*100:.1f}%->{after['switch_freq_90pct_coverage']*100:.1f}% | "
                  f"gr90: {before['grounded_frac_90pct_coverage']*100:.1f}%->{after['grounded_frac_90pct_coverage']*100:.1f}%",
                  flush=True)

    (OUT_DIR / "distillation_results.json").write_text(json.dumps(distill_results, indent=2) + "\n")

    # Plot physical observation distribution calibration overlay (seed 3407)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    colors = {"A_learned": "#1f77b4", "B_fixed_smpl_prior": "#ff7f0e", "C_det_smpl_mean": "#2ca02c"}
    for mode in MODES:
        d = obs_for_plot[mode]
        c = colors[mode]
        h = np.clip(d["heights"] * 1000.0, -80, 100)
        p = np.clip(d["pitches"], -0.6, 0.6)
        v = np.clip(d["vels"] * 100.0, -20, 20)
        axes[0].hist(h, bins=40, density=True, histtype="step", lw=1.6, color=c, label=f"{mode} (sd={np.std(d['heights'])*1000:.1f}mm)")
        axes[1].hist(p, bins=40, density=True, histtype="step", lw=1.6, color=c, label=f"{mode} (sd={np.std(d['pitches']):.3f}rad)")
        axes[2].hist(v, bins=40, density=True, histtype="step", lw=1.6, color=c, label=f"{mode} (sd={np.std(d['vels'])*100:.2f}cm/s)")
    # Overlay target Gaussian fitted from C_det_smpl_mean
    xs_h = np.linspace(-80, 100, 200)
    axes[0].plot(xs_h, (1 / (20.4 * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (xs_h / 20.4) ** 2), "k--", lw=1.2, label="Gaussian N(0, 20.4mm)")
    xs_v = np.linspace(-20, 20, 200)
    axes[2].plot(xs_v, (1 / (3.28 * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (xs_v / 3.28) ** 2), "k--", lw=1.2, label="Gaussian N(0, 3.28cm/s)")

    axes[0].set_title("Grounded Support Height (mm)"); axes[0].legend(fontsize=6.8, frameon=False); axes[0].grid(alpha=0.25)
    axes[1].set_title("Flat-State Pitch (rad)"); axes[1].legend(fontsize=6.8, frameon=False); axes[1].grid(alpha=0.25)
    axes[2].set_title("Sticking Horizontal Vel (cm/s)"); axes[2].legend(fontsize=6.8, frameon=False); axes[2].grid(alpha=0.25)
    fig.suptitle("Empirical Observation Residuals vs. Gaussian Likelihood Scale (Seed 3407, Val Panel)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "obs_calibration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\n=== STAGE II DISTILLATION & OBS CALIBRATION FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
