"""Phase 2 (Contact Model Validation) + Phase 3 (Physical Gradient Validation) + Calibration Plots.

Zero model retraining, zero UnderPressure supervision.
Uses exact train-only fitted parameters from calibration_train_val/train_val_results.json.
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
from torch.distributions import Normal
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.foot_contact.geometry import FPS, foot_frame, flat_ankle_to_toe_angle, support_point_positions
from models.foot_contact.semantics import STICK, SLIDE, FREE, classify_contact_transitions
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.region_balanced_contact_training.chain_fast import marginals
from research.region_balanced_contact_training.eval_prior import prior_marginals
from research.region_balanced_contact_training.pressure_metrics import (
    posterior as pm_posterior, score as pm_score, summary as pm_summary,
)
from research.full_dataset_contact_training.train_full import (
    STORE as DATA_STORE, make_entries, build_length_buckets, collate_batch,
)
from research.full_dataset_contact_training.eval_compare import BASE_STORE, load_config_a
from research.likelihood_calibration_validation.calibrate_on_server import (
    NU, S, MH, SH, SV, L, R, air_log, free_log, air_cdf, free_cdf,
)

EXP_DIR = ROOT / "research" / "likelihood_calibration_validation"
FIG_DIR = EXP_DIR / "figures"
C_CKPT = Path("/disk3/jaehoon/full_dataset_frozen_20261221/C_frozen_stage1_best_3407.pt")
C_S2_CKPT = Path("/disk3/jaehoon/full_dataset_frozen_20261221/C_frozen_stage2_best_3407.pt")
VAL_NPZ = Path("/disk3/jaehoon/likelihood_calib_val_arrays.npz")

CANON_SUP = [1, 1, 1, 1, 1, 2, 2]
LOG_NORM_AIR_BASE = math.log(SH * L)
TMAT_NP = classify_contact_transitions(torch.arange(7)[:, None], torch.arange(7)[None, :]).numpy()


def custom_compatibility(ank, toe, g, lens, h_mode, h_par, v_mode, v_par):
    """Exact differentiable compatibility with pluggable airborne-height & free-velocity factors.

    All unchanged terms (contact height, flat pitch, other pitch, stick speed, slide speed)
    are computed identically to models.foot_contact.likelihood.PhysicalObservationLikelihood.
    """
    B, T = ank.shape[:2]
    dev = ank.device
    valid = torch.arange(T, device=dev)[None] < lens[:, None]
    safe_a = torch.where(valid[..., None], ank, torch.zeros_like(ank))
    unit_x = torch.zeros_like(safe_a); unit_x[..., 0] = 1.0
    safe_t = torch.where(valid[..., None], toe, safe_a + unit_x)
    pts = support_point_positions(safe_a, safe_t, g)
    _, _, _, pitch = foot_frame(safe_a, safe_t)
    sup_ids = torch.tensor(CANON_SUP, device=dev)
    heights = pts[..., 1][:, :, sup_ids]  # [B, T, 7]
    state = torch.arange(7, device=dev)
    air_mask = (state == 0)[None, None]
    flat_mask = ((state == 1) | (state == 2))[None, None]

    # Height log-likelihood
    h_contact = Normal(0.0, S["contact_height_sd"]).log_prob(heights)
    if h_mode == "gaussian":
        h_air = Normal(h_par["mu"], h_par["sd"]).log_prob(heights)
    else:
        sr = float(h_par["right_local_sd"])
        log_z_air = math.log(SH * L + sr * R)
        z = (heights - MH) / torch.where(heights <= MH, torch.full_like(heights, SH), torch.full_like(heights, sr))
        h_air = -torch.where(z <= 0, 0.5 * z * z, 0.5 * (NU + 1.0) * torch.log1p(z * z / (NU + 1.0))) - log_z_air
    hll = torch.where(air_mask, h_air, h_contact)

    # Pitch log-likelihood (UNCHANGED)
    flat_tgt = flat_ankle_to_toe_angle(g)
    pflat = Normal(flat_tgt[:, None, None], S["flat_pitch_sd"]).log_prob(pitch)
    pother = Normal(S["other_pitch_mean"], S["other_pitch_sd"]).log_prob(pitch)
    pll = torch.where(flat_mask, pflat.expand(-1, -1, 7), pother.expand(-1, -1, 7))
    frame = (hll + pll) * valid[:, :, None]

    # Velocity log-likelihood
    v = (pts[:, 1:] - pts[:, :-1])[..., [0, 2]] * FPS  # [B, T-1, 3, 2]
    chosen = sup_ids[None, None, :].expand(B, T - 1, -1)
    vi = torch.gather(v[:, :, None].expand(-1, -1, 7, -1, -1), 3,
                      chosen[..., None, None].expand(-1, -1, -1, 1, 2)).squeeze(3)  # [B, T-1, 7, 2]
    tc = classify_contact_transitions(state[:, None], state[None, :])
    stick_m = (tc == STICK)[None, None]
    slide_m = (tc == SLIDE)[None, None]
    e_stick = Normal(0.0, S["stick_speed_sd"]).log_prob(vi[:, :, None]).sum(-1)
    e_slide = Normal(0.0, S["slide_speed_sd"]).log_prob(vi[:, :, None]).sum(-1)
    if v_mode == "gaussian":
        e_free = Normal(0.0, v_par["sd"]).log_prob(vi[:, :, None]).sum(-1)
    else:
        sv = float(v_par["local_sd"])
        r2 = (vi[:, :, None] ** 2).sum(-1)
        e_free = -0.5 * (NU + 2.0) * torch.log1p(r2 / (sv * sv * (NU + 2.0))) - math.log(2.0 * math.pi * sv * sv * (NU + 2.0) / NU)
    edge_ll = torch.where(stick_m, e_stick, torch.where(slide_m, e_slide, e_free))
    ve = (torch.arange(T - 1, device=dev)[None, :, None, None] + 1 < lens[:, None, None, None])
    edge_ll = edge_ll * ve
    return frame, edge_ll, {"hll": hll, "pll": pll, "e_stick": e_stick, "e_slide": e_slide, "e_free": e_free, "heights": heights, "vi": vi}


def eval_underpressure(cand, mean, device):
    data = torch.load(BASE_STORE / "underpressure_retargeted.pt", map_location="cpu", weights_only=False)["test"]
    geom = mean.to(device)
    out = {}
    with torch.no_grad():
        for pname, q in [("uniform7", np.ones(7) / 7), ("region_uniform", np.array([1/3, 1/6, 1/6, 1/12, 1/12, 1/12, 1/12]))]:
            rows = []
            for start in range(0, len(data), 64):
                ws = data[start:start + 64]
                an = torch.stack([w["ankle"] for w in ws]).to(device)
                to = torch.stack([w["toe"] for w in ws]).to(device)
                side = torch.tensor([w["side"] for w in ws], device=device)
                lens = torch.tensor([w["len"] for w in ws], device=device)
                f, e, _ = custom_compatibility(an, to, geom[side], lens, *cand)
                gam, xi, _ = pm_posterior(np.log(q), np.broadcast_to(np.log(q), (7, 7)),
                                          f.double().cpu().numpy(), e.double().cpu().numpy())
                rows.extend(pm_score(w, g, x) for w, g, x in zip(ws, gam, xi))
            level = [r for r in rows if not r["stairs"]]
            out[pname] = {"level": pm_summary(level), "all": pm_summary(rows)}
    return out


@torch.no_grad()
def eval_hml_val(cand, model_s1, model_s2, val_data, val_entries, val_batches, embs, device):
    tv_sum, n_seq = 0.0, 0
    occ = np.zeros(3, dtype=np.float64)
    for bidx in val_batches:
        ank, toe, lens, sides, txt = collate_batch(val_data["motions"], embs, val_entries, bidx, device)
        B, T = ank.shape[:2]; g = model_s1.smpl_mean[sides]
        f, e, _ = custom_compatibility(ank, toe, g, lens, *cand)
        ti, te = model_s1.contact_prior(txt, g, sides, T)
        gamma, xi = marginals(ti, f, te + e, lens)
        si, se = model_s2.contact_prior(txt, g, sides, T)
        pm = prior_marginals(si.double().cpu().numpy(), se.double().cpu().numpy())
        gd = gamma.double().cpu().numpy(); xd = xi.double().cpu().numpy()
        ln = lens.cpu().numpy()
        vt = np.arange(T)[None] < ln[:, None]
        ve = np.arange(T - 1)[None] < (ln[:, None] - 1)
        ntv = (0.5 * np.abs(pm - gd).sum(-1) * vt).sum(-1) / np.maximum(ln, 1)
        tv_sum += float(ntv.sum()); n_seq += B
        for cid in (STICK, SLIDE, FREE):
            occ[cid] += float((xd * (TMAT_NP == cid)[None, None] * ve[:, :, None, None]).sum())
    on = occ / max(occ.sum(), 1e-12)
    return {
        "prior_to_posterior_tv": tv_sum / max(n_seq, 1),
        "posterior_transition_occ": {"STICK": float(on[STICK]), "SLIDE": float(on[SLIDE]), "FREE": float(on[FREE])},
    }


def eval_phase3_gradients(candidates, model_s1, val_data, val_entries, val_batches, embs, device):
    """Phase 3: compare exact NLL terms & gradients wrt ankle/toe on identical motions & contact paths."""
    # Fixed batch of 64 val feet + fixed MAP contact path from ORIGINAL frozen likelihood
    bidx = val_batches[0]
    ank0, toe0, lens, sides, txt = collate_batch(val_data["motions"], embs, val_entries, bidx, device)
    B, T = ank0.shape[:2]; g = model_s1.smpl_mean[sides]
    with torch.no_grad():
        f0, e0, _ = custom_compatibility(ank0, toe0, g, lens, *candidates["frozen_orig"])
        ti, te = model_s1.contact_prior(txt, g, sides, T)
        gamma0, xi0 = marginals(ti, f0, te + e0, lens)
        path = gamma0.argmax(dim=-1)  # [B, T] fixed contact path
    valid_t = torch.arange(T, device=device)[None] < lens[:, None]
    valid_e = torch.arange(T - 1, device=device)[None] < (lens[:, None] - 1)
    air_m = (path == 0) & valid_t
    gr_m = (path > 0) & valid_t
    pen_m = (ank0[..., 1] < 0.08) & gr_m  # low-contact proxy
    tc_all = classify_contact_transitions(path[:, :-1], path[:, 1:])
    free_m = (tc_all == FREE) & valid_e
    stick_m = (tc_all == STICK) & valid_e

    out = {}
    ref_grads = None
    ref_unch = None
    for cname, cand in candidates.items():
        ank = ank0.detach().clone().requires_grad_(True)
        toe = toe0.detach().clone().requires_grad_(True)
        f, e, parts = custom_compatibility(ank, toe, g, lens, *cand)

        # Unchanged term exact parity check
        unch = torch.cat([parts["pll"].detach().ravel(), parts["e_stick"].detach().ravel(), parts["e_slide"].detach().ravel()])
        if ref_unch is None:
            ref_unch = unch
            unch_max_diff = 0.0
        else:
            unch_max_diff = float((unch - ref_unch).abs().max().item())

        # Path NLL = -(sum frame[t, s_t] + sum edge[t, s_t, s_{t+1}])
        b_idx = torch.arange(B, device=device)[:, None]
        t_idx = torch.arange(T, device=device)[None]
        f_sel = f[b_idx, t_idx, path] * valid_t
        e_sel = e[b_idx, torch.arange(T - 1, device=device)[None], path[:, :-1], path[:, 1:]] * valid_e
        nll = -(f_sel.sum() + e_sel.sum()) / valid_t.sum().float()
        nll.backward()

        ga = ank.grad.detach()
        gt = toe.grad.detach()
        g_all = torch.cat([ga, gt], dim=-1)  # [B, T, 6]
        if ref_grads is None:
            ref_grads = g_all
            cos_ref = 1.0
        else:
            cos_ref = float(torch.nn.functional.cosine_similarity(g_all.ravel()[None], ref_grads.ravel()[None]).item())

        air_nll = float(-parts["hll"][:, :, 0][air_m].mean().item()) if air_m.any() else 0.0
        free_nll = float(-e_sel[free_m].mean().item()) if free_m.any() else 0.0
        stick_nll = float(-e_sel[stick_m].mean().item()) if stick_m.any() else 0.0
        out[cname] = {
            "unchanged_terms_max_diff": unch_max_diff,
            "total_path_nll": float(nll.item()),
            "air_height_nll": air_nll,
            "free_vel_nll": free_nll,
            "stick_vel_nll": stick_nll,
            "grad_norm_total": float(g_all.norm().item()),
            "grad_cos_vs_orig": cos_ref,
            "air_vert_grad_rms": float(ga[..., 1][air_m].pow(2).mean().sqrt().item()) if air_m.any() else 0.0,
            "gr_vert_grad_rms": float(ga[..., 1][gr_m].pow(2).mean().sqrt().item()) if gr_m.any() else 0.0,
            "free_horiz_grad_rms": float(ga[:, :-1, [0, 2]][free_m].pow(2).mean().sqrt().item()) if free_m.any() else 0.0,
            "stick_horiz_grad_rms": float(ga[:, :-1, [0, 2]][stick_m].pow(2).mean().sqrt().item()) if stick_m.any() else 0.0,
        }
        print(f"[Grad {cname:18s}] unch_diff={unch_max_diff:.1e} cos={cos_ref:.4f} | "
              f"air_nll={air_nll:+.3f} free_nll={free_nll:+.3f} | "
              f"air_y_g={out[cname]['air_vert_grad_rms']:.4f} free_xz_g={out[cname]['free_horiz_grad_rms']:.4f} "
              f"stk_xz_g={out[cname]['stick_horiz_grad_rms']:.4f}", flush=True)
    return out


def make_plots(cal_res, p2_res):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(VAL_NPZ)
    hx, hw = d["height_x"], d["height_teacher"]
    fx, fw = d["free_x"], d["free_teacher"]
    rng = np.random.default_rng(0)
    # Weighted subsample for density & Q-Q plots
    hp = hw / hw.sum(); h_sub = rng.choice(hx, size=20000, p=hp)
    fp = fw / fw.sum(); f_sub = rng.choice(fx, size=20000, p=fp)

    h_g = cal_res["fit"]["height"]["teacher"]["gaussian"]
    h_r = cal_res["fit"]["height"]["teacher"]["robust"]
    v_g = cal_res["fit"]["free"]["teacher"]["gaussian"]
    v_r = cal_res["fit"]["free"]["teacher"]["robust"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    xh = np.linspace(-0.1, 1.0, 300)
    axes[0, 0].hist(np.clip(h_sub, -0.1, 1.0), bins=60, density=True, color="#cccccc", label="Val empirical (teacher w)")
    axes[0, 0].plot(xh, np.exp(air_log(xh, "gaussian", {"mu": MH, "sd": SH})), "--", label="Frozen Gauss")
    axes[0, 0].plot(xh, np.exp(air_log(xh, "gaussian", h_g)), ":", lw=1.8, label="Refit Gauss")
    axes[0, 0].plot(xh, np.exp(air_log(xh, "robust", h_r)), "-", lw=1.8, label="Robust (ν=3)")
    axes[0, 0].set_title("Airborne Height Density (m)"); axes[0, 0].legend(fontsize=8, frameon=False); axes[0, 0].grid(alpha=0.25)

    # Q-Q via PIT (empirical CDF quantiles vs Uniform(0,1) — clean for any CDF!)
    qs = np.linspace(0.01, 0.99, 99)
    for lbl, fn, ls in [("Frozen Gauss", lambda x: air_cdf(x, "gaussian", {"mu": MH, "sd": SH}), "--"),
                        ("Refit Gauss", lambda x: air_cdf(x, "gaussian", h_g), ":"),
                        ("Robust (ν=3)", lambda x: air_cdf(x, "robust", h_r), "-")]:
        axes[0, 1].plot(qs, np.quantile(fn(h_sub), qs), ls, lw=1.6, label=lbl)
    axes[0, 1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0, 1].set_title("Airborne Height PIT Q-Q"); axes[0, 1].set_xlabel("Theoretical quantile"); axes[0, 1].set_ylabel("Empirical CDF quantile")
    axes[0, 1].legend(fontsize=8, frameon=False); axes[0, 1].grid(alpha=0.25)

    xv = np.linspace(0.001, 4.0, 300)
    axes[1, 0].hist(np.clip(f_sub, 0, 4.0), bins=60, density=True, color="#cccccc", label="Val empirical (teacher w)")
    axes[1, 0].plot(xv, 2 * np.pi * xv * np.exp(free_log(xv, "gaussian", {"sd": SV})), "--", label="Frozen Gauss")
    axes[1, 0].plot(xv, 2 * np.pi * xv * np.exp(free_log(xv, "gaussian", v_g)), ":", lw=1.8, label="Refit Gauss")
    axes[1, 0].plot(xv, 2 * np.pi * xv * np.exp(free_log(xv, "robust", v_r)), "-", lw=1.8, label="Robust (ν=3)")
    axes[1, 0].set_title("Free Velocity Speed Density (m/s)"); axes[1, 0].legend(fontsize=8, frameon=False); axes[1, 0].grid(alpha=0.25)

    for lbl, fn, ls in [("Frozen Gauss", lambda x: free_cdf(x, "gaussian", {"sd": SV}), "--"),
                        ("Refit Gauss", lambda x: free_cdf(x, "gaussian", v_g), ":"),
                        ("Robust (ν=3)", lambda x: free_cdf(x, "robust", v_r), "-")]:
        axes[1, 1].plot(qs, np.quantile(fn(f_sub), qs), ls, lw=1.6, label=lbl)
    axes[1, 1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[1, 1].set_title("Free Velocity PIT Q-Q"); axes[1, 1].set_xlabel("Theoretical quantile"); axes[1, 1].set_ylabel("Empirical CDF quantile")
    axes[1, 1].legend(fontsize=8, frameon=False); axes[1, 1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "density_overlays_and_qq.png", dpi=150)
    plt.close(fig)

    # Trade-off bar chart across the 5 candidates on UnderPressure
    names = list(p2_res["underpressure"].keys())
    reg = [p2_res["underpressure"][n]["uniform7"]["level"]["regional_macro_f1"] for n in names]
    binf = [p2_res["underpressure"][n]["uniform7"]["level"]["binary_f1"] for n in names]
    nll = [p2_res["underpressure"][n]["uniform7"]["level"]["nll"] for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    x = np.arange(len(names))
    for ax, vals, title in ((axes[0], binf, "UP Binary Loading F1 ↑"),
                            (axes[1], reg, "UP Regional Macro-F1 ↑"),
                            (axes[2], nll, "UP Loading NLL ↓")):
        ax.bar(x, vals, color="#4c78a8")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=22, ha="right", fontsize=7.5)
        ax.set_title(title); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "validation_tradeoff.png", dpi=150)
    plt.close(fig)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cal_res = json.loads((EXP_DIR / "calibration_train_val" / "train_val_results.json").read_text())
    h_g = cal_res["fit"]["height"]["teacher"]["gaussian"]
    h_r = cal_res["fit"]["height"]["teacher"]["robust"]
    v_g = cal_res["fit"]["free"]["teacher"]["gaussian"]
    v_r = cal_res["fit"]["free"]["teacher"]["robust"]

    candidates = {
        "frozen_orig": ("gaussian", {"mu": MH, "sd": SH}, "gaussian", {"sd": SV}),
        "gauss_both": ("gaussian", h_g, "gaussian", v_g),
        "robust_height_only": ("robust", h_r, "gaussian", {"sd": SV}),
        "robust_free_only": ("gaussian", {"mu": MH, "sd": SH}, "robust", v_r),
        "robust_both": ("robust", h_r, "robust", v_r),
    }

    mean, cov, _, _ = load_smpl_buffers()
    model_s1 = load_config_a(C_CKPT, mean, cov, device)
    model_s2 = load_config_a(C_S2_CKPT, mean, cov, device)
    val_data = torch.load(DATA_STORE / "val_data.pt", map_location="cpu", weights_only=False)
    embs = torch.load(DATA_STORE / "caption_embs.pt", map_location="cpu", weights_only=False)["text_embs_fp16"]
    val_entries = make_entries(val_data, val_mode=True)
    val_batches = build_length_buckets(val_entries, 64, seed=0)

    p2 = {"underpressure": {}, "hml_val": {}}
    for cname, cand in candidates.items():
        p2["underpressure"][cname] = eval_underpressure(cand, mean, device)
        p2["hml_val"][cname] = eval_hml_val(cand, model_s1, model_s2, val_data, val_entries, val_batches, embs, device)
        up = p2["underpressure"][cname]["uniform7"]["level"]
        hv = p2["hml_val"][cname]
        print(f"[P2 {cname:18s}] UP binF1={up['binary_f1']:.4f} bal={up['balanced_accuracy']:.4f} "
              f"regF1={up['regional_macro_f1']:.4f} NLL={up['nll']:.4f} | "
              f"HML tv={hv['prior_to_posterior_tv']:.4f} occ={ {k:round(v,3) for k,v in hv['posterior_transition_occ'].items()} }", flush=True)

    p3 = eval_phase3_gradients(candidates, model_s1, val_data, val_entries, val_batches, embs, device)
    (EXP_DIR / "phase2_validation.json").write_text(json.dumps(p2, indent=2) + "\n")
    (EXP_DIR / "phase3_gradients.json").write_text(json.dumps(p3, indent=2) + "\n")
    make_plots(cal_res, p2)
    print("\n=== PHASES 2 & 3 + PLOTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
