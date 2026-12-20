"""Comparative evaluation: Full-dataset Config A vs. 512-motion Config A baseline.

Reuses the exact evaluation implementations from:
  - research/region_balanced_contact_training/eval_prior.py (prior KL, controlled prompts, laterality)
  - research/region_balanced_contact_training/pressure_metrics.py (corrected skeleton-retargeted UnderPressure)
  - research/region_balanced_contact_training/chain_fast.py (exact parallel marginals)

Does NOT use UnderPressure labels for training, early stopping, or checkpoint selection.
"""

import argparse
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

from models.foot_contact.likelihood import PhysicalObservationLikelihood
from research.fixed_geometry_contact.models_abc import ContactModelABC, load_smpl_buffers
from research.region_balanced_contact_training.chain_fast import marginals
from research.region_balanced_contact_training.eval_prior import (
    PROMPTS, prior_marginals, sample, safe_log,
)
from research.region_balanced_contact_training.pressure_metrics import (
    posterior as pm_posterior, score as pm_score, summary as pm_summary, bootstrap as pm_bootstrap,
)
from research.full_dataset_contact_training.train_full import (
    STORE as FULL_STORE, OUT_DIR, make_entries, build_length_buckets, collate_batch,
)

BASE_STORE = Path("/disk3/jaehoon/region_balanced_contact_20261221")
FIG_DIR = OUT_DIR / "figures"

GROUP_3 = np.array([0, 1, 1, 2, 2, 2, 2])  # 0=air, 1=flat, 2=anterior
GROUP_2 = np.array([0, 1, 1, 1, 1, 1, 1])  # 0=air, 1=grounded


def episode_stats(paths, lengths, mapping):
    """Compute episode duration stats (frames & sec) and short-episode (<=3 frames) prevalence."""
    durs = []
    for p_b, L in zip(paths, lengths):
        for row in p_b[:, :L]:
            seq = mapping[row]
            cuts = np.r_[0, np.where(np.diff(seq) != 0)[0] + 1, L]
            durs.extend(np.diff(cuts).tolist())
    durs = np.asarray(durs, dtype=np.float64)
    return {
        "n_episodes": int(len(durs)),
        "mean_frames": float(durs.mean()),
        "median_frames": float(np.median(durs)),
        "q10_q90_frames": [float(np.quantile(durs, 0.1)), float(np.quantile(durs, 0.9))],
        "short_le3_frac": float((durs <= 3).mean()),
    }


def load_config_a(ckpt_path, mean, cov, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    m = ContactModelABC("C_det_smpl_mean", torch.zeros(15), torch.ones(15), mean, cov).to(device)
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


@torch.no_grad()
def eval_val_prior(model, teacher, val_data, val_entries, val_batches, text_embs, device, n_mc=8, seed=0):
    """Exact held-out KL decomposition + sampled episode duration/occupancy/bilateral/deranged stats."""
    tot_n = 0
    kl_pi_sum = 0.0
    kl_m_sum = 0.0
    trans_sum = 0.0
    ce_cor_sum = 0.0
    ce_der_sum = 0.0
    node_tv_sum = 0.0
    sw_list, gr_list = [], []
    stick_occ, slide_occ, free_occ = [], [], []
    all_paths, all_lens = [], []
    bilat_alt, bilat_sync = [], []

    for bi, bidx in enumerate(val_batches):
        ank, toe, lens, sides, txt = collate_batch(val_data["motions"], text_embs, val_entries, bidx, device)
        B, T = ank.shape[:2]
        g = model.smpl_mean[sides]
        f_t, e_t = teacher.compatibility(ank, toe, g, lens)
        ti, te = teacher.contact_prior(txt, g, sides, T)
        gamma, xi = marginals(ti, f_t, te + e_t, lens)

        si, se = model.contact_prior(txt, g, sides, T)
        # Deranged caption within batch
        txt_d = txt.roll(2, dims=0)
        di, de = model.contact_prior(txt_d, g, sides, T)

        gd = gamma.double().cpu().numpy()
        xd = xi.double().cpu().numpy()
        si_np = si.double().cpu().numpy()
        se_np = se.double().cpu().numpy()
        di_np = di.double().cpu().numpy()
        de_np = de.double().cpu().numpy()
        ln_np = lens.cpu().numpy()

        pm = prior_marginals(si_np, se_np)
        valid_t = np.arange(T)[None] < ln_np[:, None]
        valid_e = np.arange(T - 1)[None] < (ln_np[:, None] - 1)

        hi = -(gd[:, 0] * safe_log(gd[:, 0])).sum(-1)
        li = -(gd[:, 0] * si_np).sum(-1)
        cond = xd / np.maximum(gd[:, :-1, :, None], 1e-300)
        ht = -(xd * safe_log(cond)).sum((-1, -2)) * valid_e
        lt = -(xd * se_np).sum((-1, -2)) * valid_e

        li_d = -(gd[:, 0] * di_np).sum(-1)
        lt_d = -(xd * de_np).sum((-1, -2)) * valid_e

        kl_pi_sum += float((li - hi).clip(min=0).sum())
        kl_m_sum += float((lt - ht).clip(min=0).sum())
        trans_sum += float(valid_e.sum())
        ce_cor_sum += float((li + lt.sum(-1)).sum())
        ce_der_sum += float((li_d + lt_d.sum(-1)).sum())
        ntv = 0.5 * np.abs(pm - gd).sum(-1)
        node_tv_sum += float((ntv * valid_t).sum()) / max(float(valid_t.sum()), 1.0) * B
        tot_n += B

        # Sample CRN paths for episode duration / occupancy / bilateral stats
        rng = np.random.default_rng(1000 + seed * 100 + bi)
        u = np.clip(rng.random((B, n_mc, T)), 1e-7, 1 - 1e-7)
        paths = sample(si_np, se_np, u)  # [B, S, T]
        for i in range(B):
            L = int(ln_np[i])
            p_i = paths[i, :, :L]
            sw_list.append(float((p_i[:, 1:] != p_i[:, :-1]).mean()))
            gr_list.append(float((p_i > 0).mean()))
            all_paths.append(p_i)
            all_lens.append(L)
            # Approximate regime occupancy from state transitions
            if L > 1:
                p0, p1 = p_i[:, :-1], p_i[:, 1:]
                is_free = (p0 == 0) | (p1 == 0)
                is_stick = (~is_free) & (p1 % 2 == 1)
                is_slide = (~is_free) & (p1 % 2 == 0)
                free_occ.append(float(is_free.mean()))
                stick_occ.append(float(is_stick.mean()))
                slide_occ.append(float(is_slide.mean()))
        # Bilateral conditional-independence check on even/odd L/R pairs (same motion)
        if B >= 2:
            for i in range(0, B - 1, 2):
                if ln_np[i] == ln_np[i + 1]:
                    L = int(ln_np[i])
                    lg = paths[i, :, :L] > 0
                    rg = paths[i + 1, :, :L] > 0
                    bilat_alt.append(float((lg ^ rg).mean()))
                    bilat_sync.append(float((lg == rg).mean()))

    return {
        "n_foot_seqs": tot_n,
        "kl_pi_per_seq": kl_pi_sum / tot_n,
        "kl_m_per_trans": kl_m_sum / max(trans_sum, 1.0),
        "kl_total_per_seq": (kl_pi_sum + kl_m_sum) / tot_n,
        "ce_correct_per_seq": ce_cor_sum / tot_n,
        "ce_deranged_per_seq": ce_der_sum / tot_n,
        "text_advantage_per_seq": (ce_der_sum - ce_cor_sum) / tot_n,
        "node_marginal_tv": node_tv_sum / tot_n,
        "switch_rate": float(np.mean(sw_list)),
        "grounded_frac": float(np.mean(gr_list)),
        "stick_occ": float(np.mean(stick_occ)),
        "slide_occ": float(np.mean(slide_occ)),
        "free_occ": float(np.mean(free_occ)),
        "bilat_alt": float(np.mean(bilat_alt)) if bilat_alt else 0.0,
        "bilat_sync": float(np.mean(bilat_sync)) if bilat_sync else 0.0,
        "episodes_7state": episode_stats(all_paths, all_lens, np.arange(7)),
        "episodes_3cat": episode_stats(all_paths, all_lens, GROUP_3),
        "episodes_binary": episode_stats(all_paths, all_lens, GROUP_2),
    }


@torch.no_grad()
def eval_controlled_prompts(model, clip_model, device):
    """Exact prior marginal responsiveness on controlled prompts including explicit left/right single-leg."""
    T = 100
    g = model.smpl_mean.to(device)  # [2, 6]
    tok = clip.tokenize(PROMPTS, truncate=True).to(device)
    emb = clip_model.encode_text(tok).float()  # [P, 512]
    out = {}
    for pi, pr in enumerate(PROMPTS):
        e2 = emb[pi:pi + 1].expand(2, -1)
        sd = torch.tensor([0, 1], device=device)
        ini, edge = model.contact_prior(e2, g, sd, T)
        pm = prior_marginals(ini.double().cpu().numpy(), edge.double().cpu().numpy())  # [2, T, 7]
        gr_l = float((1.0 - pm[0, :, 0]).mean())
        gr_r = float((1.0 - pm[1, :, 0]).mean())
        out[pr] = {"grounded_L": gr_l, "grounded_R": gr_r, "L_minus_R": gr_l - gr_r,
                   "flat_L": float(pm[0, :, 1:3].sum(-1).mean()), "ant_L": float(pm[0, :, 3:7].sum(-1).mean()),
                   "gr_t_L_start_mid_end": [float(1 - pm[0, 5, 0]), float(1 - pm[0, 50, 0]), float(1 - pm[0, 95, 0])]}
    # Explicit laterality contrast: ("balances on left leg" vs "balances on right leg")
    ll = out["A person balances on the left leg."]["L_minus_R"]
    rr = out["A person balances on the right leg."]["L_minus_R"]
    out["_laterality_contrast"] = {"left_leg_L_minus_R": ll, "right_leg_L_minus_R": rr, "delta_LL_minus_RR": ll - rr}
    # Temporal stop contrast: start vs end grounded diff for "walks then stops"
    ws = out["A person walks then stops."]["gr_t_L_start_mid_end"]
    out["_stop_temporal_shift"] = {"end_minus_start": ws[2] - ws[0], "vals": ws}
    return out


@torch.no_grad()
def eval_retargeted_pressure(model, mean, device):
    """Evaluation-only corrected skeleton-retargeting UnderPressure test set."""
    data = torch.load(BASE_STORE / "underpressure_retargeted.pt", map_location="cpu", weights_only=False)["test"]
    geom = mean.to(device)
    lik = PhysicalObservationLikelihood().to(device).eval()
    sd = model.state_dict()
    lik.load_state_dict({k: v for k, v in sd.items() if k in dict(lik.named_parameters())})
    out = {}
    for pname, q in [("uniform7", np.ones(7) / 7), ("region_uniform", np.array([1/3, 1/6, 1/6, 1/12, 1/12, 1/12, 1/12]))]:
        rows = []
        for start in range(0, len(data), 64):
            ws = data[start:start + 64]
            an = torch.stack([w["ankle"] for w in ws]).to(device)
            to = torch.stack([w["toe"] for w in ws]).to(device)
            side = torch.tensor([w["side"] for w in ws], device=device)
            lens = torch.tensor([w["len"] for w in ws], device=device)
            f, e = lik.compatibility(an, to, geom[side], lens)
            gam, xi, _ = pm_posterior(np.log(q), np.broadcast_to(np.log(q), (7, 7)),
                                      f.double().cpu().numpy(), e.double().cpu().numpy())
            rows.extend(pm_score(w, g, x) for w, g, x in zip(ws, gam, xi))
        level = [r for r in rows if not r["stairs"]]
        out[pname] = {"level": pm_summary(level), "all": pm_summary(rows)}
    return out


def make_curves_figure(log_data, out_path):
    s1 = log_data["stage1"]
    s2 = log_data["stage2"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))
    ep1 = [r["epoch"] for r in s1]
    axes[0].plot(ep1, [r["train_seq"] for r in s1], "o-", label="Train -logZ/seq")
    axes[0].plot(ep1, [r["val_seq"] for r in s1], "s-", label="Val -logZ/seq")
    axes[0].set_title("Stage I Convergence (Full HumanML3D)"); axes[0].set_xlabel("Epoch")
    axes[0].legend(fontsize=8, frameon=False); axes[0].grid(alpha=0.25)

    ep2 = [r["epoch"] for r in s2]
    axes[1].plot(ep2, [r["train_seq"] for r in s2], "o-", label="Train distill/seq")
    axes[1].plot(ep2, [r["val_seq"] for r in s2], "s-", label="Val distill/seq")
    axes[1].set_title("Stage II Prior Distillation"); axes[1].set_xlabel("Epoch")
    axes[1].legend(fontsize=8, frameon=False); axes[1].grid(alpha=0.25)

    axes[2].plot(ep1, [r["scales"]["contact_height_sd"] * 1000 for r in s1], "o-", label="contact_h_sd (mm)")
    axes[2].plot(ep1, [r["scales"]["air_height_mean"] * 1000 for r in s1], "s-", label="air_h_mean (mm)")
    axes[2].plot(ep1, [r["scales"]["stick_speed_sd"] * 100 for r in s1], "^-", label="stick_spd_sd (cm/s)")
    axes[2].set_title("Stage I Likelihood Parameters"); axes[2].set_xlabel("Epoch")
    axes[2].legend(fontsize=7.5, frameon=False); axes[2].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3407)
    args = p.parse_args()
    seed = args.seed

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mean, cov, _, _ = load_smpl_buffers()
    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()

    val_data = torch.load(FULL_STORE / "val_data.pt", map_location="cpu", weights_only=False)
    text_embs = torch.load(FULL_STORE / "caption_embs.pt", map_location="cpu", weights_only=False)["text_embs_fp16"]
    val_entries = make_entries(val_data, val_mode=True)
    val_batches = build_length_buckets(val_entries, 64, seed=0)

    b_s1 = load_config_a(BASE_STORE / f"A_stage1_{seed}.pt", mean, cov, device)
    b_s2 = load_config_a(BASE_STORE / f"A_stage2_{seed}.pt", mean, cov, device)
    f_s1 = load_config_a(FULL_STORE / f"A_full_stage1_best_{seed}.pt", mean, cov, device)
    f_s2 = load_config_a(FULL_STORE / f"A_full_stage2_best_{seed}.pt", mean, cov, device)

    print(f"Evaluating seed {seed}: 512-motion baseline vs full-dataset Config A...", flush=True)
    summary = {
        "seed": seed,
        "scales": {
            "base_512_s1": {k: float(v.item()) for k, v in b_s1.scales().items()},
            "full_s1": {k: float(v.item()) for k, v in f_s1.scales().items()},
        },
        "prior_own_teacher": {
            "base_512_s2": eval_val_prior(b_s2, b_s1, val_data, val_entries, val_batches, text_embs, device, seed=seed),
            "full_s2": eval_val_prior(f_s2, f_s1, val_data, val_entries, val_batches, text_embs, device, seed=seed),
        },
        "prior_common_512_teacher": {
            "base_512_s2": eval_val_prior(b_s2, b_s1, val_data, val_entries, val_batches, text_embs, device, seed=seed),
            "full_s2": eval_val_prior(f_s2, b_s1, val_data, val_entries, val_batches, text_embs, device, seed=seed),
        },
        "controlled_prompts": {
            "base_512_s2": eval_controlled_prompts(b_s2, clip_model, device),
            "full_s2": eval_controlled_prompts(f_s2, clip_model, device),
        },
        "underpressure_retargeted": {
            "base_512_s1": eval_retargeted_pressure(b_s1, mean, device),
            "full_s1": eval_retargeted_pressure(f_s1, mean, device),
        },
    }
    (OUT_DIR / f"SUMMARY_seed{seed}.json").write_text(json.dumps(summary, indent=2) + "\n")

    log_path = OUT_DIR / f"train_log_seed{seed}.json"
    if log_path.exists():
        make_curves_figure(json.loads(log_path.read_text()), FIG_DIR / f"curves_seed{seed}.png")

    for name in ("base_512_s2", "full_s2"):
        r = summary["prior_own_teacher"][name]
        cp = summary["controlled_prompts"][name]
        print(f"[{name:12s}] KL_pi={r['kl_pi_per_seq']:.3f} KL_M/t={r['kl_m_per_trans']:.3f} "
              f"adv={r['text_advantage_per_seq']:+.2f} tv={r['node_marginal_tv']:.3f} "
              f"bin_med={r['episodes_binary']['median_frames']:.1f}f (short={r['episodes_binary']['short_le3_frac']*100:.1f}%) | "
              f"lat_delta={cp['_laterality_contrast']['delta_LL_minus_RR']:+.4f} "
              f"stop_shift={cp['_stop_temporal_shift']['end_minus_start']:+.4f}", flush=True)
    for name in ("base_512_s1", "full_s1"):
        up = summary["underpressure_retargeted"][name]["uniform7"]["level"]
        print(f"[UP {name:12s}] {json.dumps({k: round(v, 4) for k, v in up.items() if isinstance(v, (int, float))})}", flush=True)


if __name__ == "__main__":
    main()
