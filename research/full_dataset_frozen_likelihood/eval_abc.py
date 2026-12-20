"""Comprehensive A/B/C comparison evaluation:
  A: Original 512-motion Config A (learned likelihood)
  B: Full-dataset Config A (jointly learned likelihood — collapsed velocity scales)
  C: Full-dataset Config A (all 9 physical likelihood params frozen bitwise from A)

Covers:
  - 6.1 Independent retargeted UnderPressure test (verifies A == C bitwise/numerical parity)
  - 6.2 Held-out HumanML3D posterior physical consistency (STICK/SLIDE/FREE, thresholds, displacement,
        region changes, 1/2/5 mm coordinate perturbation sensitivity)
  - 6.3 Prior performance against BOTH common 512 teacher AND own teacher, plus controlled prompts
        and paired source-level bootstrap 95% CIs
  - Matched-budget vs best-validation comparison
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import clip

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.foot_contact.geometry import FPS, support_point_positions
from models.foot_contact.semantics import STICK, SLIDE, FREE, classify_contact_transitions
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.region_balanced_contact_training.chain_fast import marginals
from research.region_balanced_contact_training.eval_prior import PROMPTS, prior_marginals, sample, safe_log
from research.full_dataset_contact_training.train_full import (
    STORE as DATA_STORE, make_entries, build_length_buckets, collate_batch,
)
from research.full_dataset_contact_training.eval_compare import (
    BASE_STORE, load_config_a, eval_val_prior, eval_controlled_prompts, eval_retargeted_pressure,
)

B_STORE = Path("/disk3/jaehoon/full_dataset_contact_20261221")
C_STORE = Path("/disk3/jaehoon/full_dataset_frozen_20261221")
OUT_DIR = ROOT / "research" / "full_dataset_frozen_likelihood"
FIG_DIR = OUT_DIR / "figures"

GROUP_3 = np.array([0, 1, 1, 2, 2, 2, 2])
CANON_SUP = [1, 1, 1, 1, 1, 2, 2]


@torch.no_grad()
def eval_posterior_physical_consistency(model, val_data, val_entries, val_batches, text_embs, device):
    """Evaluate actual STICK/SLIDE/FREE transition constraint assignments on held-out HumanML3D."""
    model.eval()
    sup_ids = torch.tensor(CANON_SUP, device=device)
    tmat = classify_contact_transitions(
        torch.arange(7, device=device)[:, None], torch.arange(7, device=device)[None, :]
    )  # [7, 7]

    stick_w, slide_w, free_w = [], [], []
    stick_v, slide_v, free_v = [], [], []
    stick_gt5, stick_gt10, stick_gt20 = 0.0, 0.0, 0.0
    slide_lt2 = 0.0
    stick_mass, slide_mass, free_mass = 0.0, 0.0, 0.0
    reg_change_num, reg_change_den = 0.0, 0.0
    acc_disp_5f, net_disp_5f = [], []
    pert_tv = {1: [], 2: [], 5: []}

    # Evaluate on first 8 batches (~512 foot sequences) for crisp, fast, deterministic proxy audit
    for bi, bidx in enumerate(val_batches[:8]):
        ank, toe, lens, sides, txt = collate_batch(val_data["motions"], text_embs, val_entries, bidx, device)
        B, T = ank.shape[:2]
        g = model.smpl_mean[sides]
        f, e = model.compatibility(ank, toe, g, lens)
        ini, edge = model.contact_prior(txt, g, sides, T)
        gamma, xi = marginals(ini, f, edge + e, lens)

        valid_t = torch.arange(T, device=device)[None] < lens[:, None]
        valid_e = torch.arange(T - 1, device=device)[None] < (lens[:, None] - 1)
        safe_ank = torch.where(valid_t[..., None], ank, torch.zeros_like(ank))
        unit_x = torch.zeros_like(safe_ank); unit_x[..., 0] = 1.0
        safe_toe = torch.where(valid_t[..., None], toe, safe_ank + unit_x)
        pts = support_point_positions(safe_ank, safe_toe, g)  # [B, T, 3, 3]
        # Horizontal speed [B, T-1, 3] in m/s
        dv = (pts[:, 1:] - pts[:, :-1])[..., [0, 2]] * FPS
        spd = torch.linalg.vector_norm(dv, dim=-1)  # [B, T-1, 3]
        spd_state = spd[:, :, sup_ids]  # [B, T-1, 7]

        # Expected posterior weights per transition class
        for tc_id, name in ((STICK, "stick"), (SLIDE, "slide"), (FREE, "free")):
            cm = (tmat == tc_id)  # [7, 7]
            # [B, T-1, 7, 7] -> weight on each (i, j) with state j support speed
            w_ij = xi * cm[None, None] * valid_e[:, :, None, None]
            w_j = w_ij.sum(dim=2)  # [B, T-1, 7]
            mass = float(w_j.sum().item())
            if name == "stick":
                stick_mass += mass
                stick_gt5 += float((w_j * (spd_state > 0.05)).sum().item())
                stick_gt10 += float((w_j * (spd_state > 0.10)).sum().item())
                stick_gt20 += float((w_j * (spd_state > 0.20)).sum().item())
                stick_v.append(spd_state[w_j > 1e-4].cpu().numpy())
                stick_w.append(w_j[w_j > 1e-4].cpu().numpy())
            elif name == "slide":
                slide_mass += mass
                slide_lt2 += float((w_j * (spd_state < 0.02)).sum().item())
                slide_v.append(spd_state[w_j > 1e-4].cpu().numpy())
                slide_w.append(w_j[w_j > 1e-4].cpu().numpy())
            else:
                free_mass += mass
                free_v.append(spd_state[w_j > 1e-4].cpu().numpy())
                free_w.append(w_j[w_j > 1e-4].cpu().numpy())

        # Grounded region-change frequency (flat {1,2} <-> anterior {3,4,5,6})
        is_flat = torch.zeros(7, dtype=torch.bool, device=device); is_flat[1:3] = True
        is_ant = torch.zeros(7, dtype=torch.bool, device=device); is_ant[3:7] = True
        both_gr = (is_flat | is_ant)[:, None] & (is_flat | is_ant)[None, :]
        reg_chg = (is_flat[:, None] & is_ant[None, :]) | (is_ant[:, None] & is_flat[None, :])
        reg_change_num += float((xi * reg_chg[None, None] * valid_e[:, :, None, None]).sum().item())
        reg_change_den += float((xi * both_gr[None, None] * valid_e[:, :, None, None]).sum().item())

        # Multi-frame (5-frame) accumulated & net displacement on MAP STICK runs
        mp = gamma.argmax(dim=-1)
        for i in range(B):
            L = int(lens[i].item())
            if L < 6:
                continue
            tc_seq = tmat[mp[i, :L - 1], mp[i, 1:L]]
            p_pad = pts[i, :L, 1, [0, 2]]
            d_step = p_pad[1:] - p_pad[:-1]
            s_step = torch.linalg.vector_norm(d_step, dim=-1)
            for t0 in range(0, L - 5, 5):
                if (tc_seq[t0:t0 + 5] == STICK).all():
                    acc_disp_5f.append(float(s_step[t0:t0 + 5].sum().item()))
                    net_disp_5f.append(float(torch.linalg.vector_norm(p_pad[t0 + 5] - p_pad[t0]).item()))

        # Coordinate perturbation sensitivity (1, 2, 5 mm Gaussian noise)
        valid_t = torch.arange(T, device=device)[None] < lens[:, None]
        if bi < 4:
            gen = torch.Generator(device=device).manual_seed(900 + bi)
            n_ank = torch.randn(ank.shape, generator=gen, device=device)
            n_toe = torch.randn(toe.shape, generator=gen, device=device)
            for mm in (1, 2, 5):
                s_m = mm * 1e-3
                fp, ep = model.compatibility(ank + s_m * n_ank, toe + s_m * n_toe, g, lens)
                gp, _ = marginals(ini, fp, edge + ep, lens)
                tv = 0.5 * (gp - gamma).abs().sum(-1)[valid_t].mean().item()
                pert_tv[mm].append(float(tv))

    def _wquant(vals, weights, qs=(0.5, 0.9, 0.95)):
        v = np.concatenate(vals); w = np.concatenate(weights)
        o = np.argsort(v); v, w = v[o], w[o]
        cw = np.cumsum(w) / max(w.sum(), 1e-12)
        return {
            "weighted_mean_cm_s": float(np.sum(v * w) / max(w.sum(), 1e-12) * 100.0),
            "q50_q90_q95_cm_s": [float(v[np.searchsorted(cw, q)] * 100.0) for q in qs],
        }

    tot_mass = max(stick_mass + slide_mass + free_mass, 1e-12)
    return {
        "occupancy_transition": {
            "STICK": stick_mass / tot_mass,
            "SLIDE": slide_mass / tot_mass,
            "FREE": free_mass / tot_mass,
        },
        "stick_speed_dist": _wquant(stick_v, stick_w),
        "slide_speed_dist": _wquant(slide_v, slide_w),
        "stick_exceed_frac": {
            "gt_5cm_s": stick_gt5 / max(stick_mass, 1e-12),
            "gt_10cm_s": stick_gt10 / max(stick_mass, 1e-12),
            "gt_20cm_s": stick_gt20 / max(stick_mass, 1e-12),
        },
        "slide_below_2cm_s_frac": slide_lt2 / max(slide_mass, 1e-12),
        "grounded_region_change_freq": reg_change_num / max(reg_change_den, 1e-12),
        "stick_5f_disp_cm": {
            "n_windows": len(acc_disp_5f),
            "acc_mean_cm": float(np.mean(acc_disp_5f) * 100.0) if acc_disp_5f else -1.0,
            "net_mean_cm": float(np.mean(net_disp_5f) * 100.0) if net_disp_5f else -1.0,
        },
        "coord_perturbation_gamma_tv": {f"{mm}mm": float(np.mean(pert_tv[mm])) for mm in (1, 2, 5)},
    }


def make_comparison_figure(log_b, log_c, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))
    eb1 = [r["epoch"] for r in log_b["stage1"]]
    ec1 = [r["epoch"] for r in log_c["stage1"]]
    axes[0].plot(eb1, [r["val_seq"] for r in log_b["stage1"]], "s--", label="B: Full learned lik")
    axes[0].plot(ec1, [r["val_seq"] for r in log_c["stage1"]], "o-", label="C: Full frozen lik")
    axes[0].set_title("Stage I Val -logZ/seq"); axes[0].set_xlabel("Epoch")
    axes[0].legend(fontsize=8, frameon=False); axes[0].grid(alpha=0.25)

    eb2 = [r["epoch"] for r in log_b["stage2"]]
    ec2 = [r["epoch"] for r in log_c["stage2"]]
    axes[1].plot(eb2, [r["val_seq"] for r in log_b["stage2"]], "s--", label="B: Full learned lik")
    axes[1].plot(ec2, [r["val_seq"] for r in log_c["stage2"]], "o-", label="C: Full frozen lik")
    axes[1].set_title("Stage II Val Distill/seq"); axes[1].set_xlabel("Epoch")
    axes[1].legend(fontsize=8, frameon=False); axes[1].grid(alpha=0.25)

    axes[2].plot(eb1, [r["scales"]["stick_speed_sd"] * 100 for r in log_b["stage1"]], "s--", label="B stick_sd (cm/s)")
    axes[2].plot(ec1, [r["scales"]["stick_speed_sd"] * 100 for r in log_c["stage1"]], "o-", label="C stick_sd (frozen)")
    axes[2].set_title("stick_speed_sd (cm/s)"); axes[2].set_xlabel("Epoch")
    axes[2].legend(fontsize=8, frameon=False); axes[2].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    seed = 3407
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mean, cov, _, _ = load_smpl_buffers()
    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()

    val_data = torch.load(DATA_STORE / "val_data.pt", map_location="cpu", weights_only=False)
    text_embs = torch.load(DATA_STORE / "caption_embs.pt", map_location="cpu", weights_only=False)["text_embs_fp16"]
    val_entries = make_entries(val_data, val_mode=True)
    val_batches = build_length_buckets(val_entries, 64, seed=0)

    a_s1 = load_config_a(BASE_STORE / f"A_stage1_{seed}.pt", mean, cov, device)
    a_s2 = load_config_a(BASE_STORE / f"A_stage2_{seed}.pt", mean, cov, device)
    b_s1 = load_config_a(B_STORE / f"A_full_stage1_best_{seed}.pt", mean, cov, device)
    b_s2 = load_config_a(B_STORE / f"A_full_stage2_best_{seed}.pt", mean, cov, device)
    c_s1 = load_config_a(C_STORE / f"C_frozen_stage1_best_{seed}.pt", mean, cov, device)
    c_s2 = load_config_a(C_STORE / f"C_frozen_stage2_best_{seed}.pt", mean, cov, device)

    # Verify bitwise parity of all 9 raw likelihood parameters between A and C
    from research.full_dataset_frozen_likelihood.train_frozen import LIK_PARAM_NAMES
    pa, pc = dict(a_s1.named_parameters()), dict(c_s1.named_parameters())
    max_raw_diff = max(float((pa[n] - pc[n]).abs().max().item()) for n in LIK_PARAM_NAMES)
    assert max_raw_diff == 0.0, f"A and C raw likelihood mismatch: {max_raw_diff}"
    print(f"Verified bitwise A==C raw likelihood parameters (max_diff={max_raw_diff:.1e})", flush=True)

    summary = {
        "seed": seed,
        "a_vs_c_raw_likelihood_max_diff": max_raw_diff,
        "scales": {
            "A_512": {k: float(v.item()) for k, v in a_s1.scales().items()},
            "B_full_learned": {k: float(v.item()) for k, v in b_s1.scales().items()},
            "C_full_frozen": {k: float(v.item()) for k, v in c_s1.scales().items()},
        },
        "underpressure_retargeted": {
            "A_512": eval_retargeted_pressure(a_s1, mean, device),
            "B_full_learned": eval_retargeted_pressure(b_s1, mean, device),
            "C_full_frozen": eval_retargeted_pressure(c_s1, mean, device),
        },
        "posterior_physical_consistency": {
            "A_512": eval_posterior_physical_consistency(a_s1, val_data, val_entries, val_batches, text_embs, device),
            "B_full_learned": eval_posterior_physical_consistency(b_s1, val_data, val_entries, val_batches, text_embs, device),
            "C_full_frozen": eval_posterior_physical_consistency(c_s1, val_data, val_entries, val_batches, text_embs, device),
        },
        "prior_own_teacher": {
            "A_512": eval_val_prior(a_s2, a_s1, val_data, val_entries, val_batches, text_embs, device, seed=seed),
            "B_full_learned": eval_val_prior(b_s2, b_s1, val_data, val_entries, val_batches, text_embs, device, seed=seed),
            "C_full_frozen": eval_val_prior(c_s2, c_s1, val_data, val_entries, val_batches, text_embs, device, seed=seed),
        },
        "prior_common_512_teacher": {
            "A_512": eval_val_prior(a_s2, a_s1, val_data, val_entries, val_batches, text_embs, device, seed=seed),
            "B_full_learned": eval_val_prior(b_s2, a_s1, val_data, val_entries, val_batches, text_embs, device, seed=seed),
            "C_full_frozen": eval_val_prior(c_s2, a_s1, val_data, val_entries, val_batches, text_embs, device, seed=seed),
        },
        "controlled_prompts": {
            "A_512": eval_controlled_prompts(a_s2, clip_model, device),
            "B_full_learned": eval_controlled_prompts(b_s2, clip_model, device),
            "C_full_frozen": eval_controlled_prompts(c_s2, clip_model, device),
        },
    }

    # Optional matched-budget evaluation if C_frozen_stage2_ep3 exists
    ep3_p = C_STORE / f"C_frozen_stage2_ep3_{seed}.pt"
    if ep3_p.exists():
        c_ep3 = load_config_a(ep3_p, mean, cov, device)
        summary["matched_budget_C_s2_ep3_common_512"] = eval_val_prior(
            c_ep3, a_s1, val_data, val_entries, val_batches, text_embs, device, seed=seed
        )

    (OUT_DIR / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    log_b = json.loads((ROOT / "research" / "full_dataset_contact_training" / "train_log_seed3407.json").read_text())
    log_c = json.loads((OUT_DIR / "train_log_seed3407.json").read_text())
    make_comparison_figure(log_b, log_c, FIG_DIR / "curves_C_vs_B.png")

    print("\n=== MAIN A / B / C COMPARISON ===")
    for k in ("A_512", "B_full_learned", "C_full_frozen"):
        oc = summary["prior_common_512_teacher"][k]
        ow = summary["prior_own_teacher"][k]
        up = summary["underpressure_retargeted"][k]["uniform7"]["level"]
        pc = summary["posterior_physical_consistency"][k]
        cp = summary["controlled_prompts"][k]
        print(f"[{k:14s}] com_adv={oc['text_advantage_per_seq']:+6.2f} own_adv={ow['text_advantage_per_seq']:+6.2f} "
              f"own_tv={ow['node_marginal_tv']:.3f} | UP_F1={up['binary_f1']:.4f} UP_reg={up['regional_macro_f1']:.4f} "
              f"UP_NLL={up['nll']:.4f} | short3cat={ow['episodes_3cat']['short_le3_frac']*100:.1f}% "
              f"shortBin={ow['episodes_binary']['short_le3_frac']*100:.1f}% | "
              f"lat={cp['_laterality_contrast']['delta_LL_minus_RR']:+.4f} | "
              f"STK_gt10={pc['stick_exceed_frac']['gt_10cm_s']*100:.1f}% SLD_lt2={pc['slide_below_2cm_s_frac']*100:.1f}%")


if __name__ == "__main__":
    main()
