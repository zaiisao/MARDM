"""Matched 3-seed standalone contact-model campaign: A_learned vs B_fixed_smpl_prior vs C_det_smpl_mean.

Standalone only — NO diffusion / MARDM generator training.
Reuses canonical HumanML3D splits, exact SMPL anatomical buffers (models/foot_contact/support_geometry.json),
canonical forward-backward / partition-function chain, and weak_contact_states initialization.

Checkpoints saved to /disk3/jaehoon/fixed_geometry_contact_20261220/.
"""

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import clip
from models.foot_contact.chain import exact_edge_marginals, chain_log_partition_forward
from models.foot_contact.geometry import FPS, support_point_positions
from models.foot_contact.posterior import weak_contact_states
from models.foot_contact.semantics import STICK, SLIDE, FREE, classify_contact_transitions
from utils.motion_process import recover_from_ric
from research.fixed_geometry_contact.models_abc import ContactModelABC, load_smpl_buffers

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
CKPT_DIR = Path("/disk3/jaehoon/fixed_geometry_contact_20261220")
OUT_DIR = ROOT / "research" / "fixed_geometry_contact" / "results"

MODES = ("A_learned", "B_fixed_smpl_prior", "C_det_smpl_mean")
SEEDS = (3407, 3408, 3409)
N_TRAIN_MOTIONS = 512
N_VAL_MOTIONS = 128
N_STEPS = 400
BATCH_SIZE = 16
LR = 1e-3
OMEGA_WEAK = 0.0  # pure PDF-aligned compatibility + KL objective; weak path tracked as diagnostic
LEFT_ANKLE, LEFT_TOE = 7, 10
RIGHT_ANKLE, RIGHT_TOE = 8, 11


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split_dataset(split_file: str, max_n: int, clip_model, device):
    ids = [l.strip() for l in (DATA_ROOT / split_file).read_text().splitlines() if l.strip()]
    rng = np.random.default_rng(12345 if "train" in split_file else 54321)
    rng.shuffle(ids)
    ankles, toes, lens, sides, caps = [], [], [], [], []
    for mid in ids:
        if len(lens) >= max_n * 2:
            break
        vp = DATA_ROOT / "new_joint_vecs" / f"{mid}.npy"
        tp = DATA_ROOT / "texts" / f"{mid}.txt"
        if not vp.exists() or not tp.exists():
            continue
        arr = np.load(vp)[:, :67].astype(np.float32)
        if len(arr) < 16 or len(arr) > 196 or not np.isfinite(arr).all():
            continue
        # Quick validity check on foot frame (no zero-length or vertical feet)
        w = recover_from_ric(torch.from_numpy(arr).unsqueeze(0), 22)[0].numpy()
        ok = True
        for ai, ti in ((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE)):
            d = w[:, ti] - w[:, ai]
            ln = np.linalg.norm(d, axis=-1)
            if (ln < 1e-4).any() or (np.abs(d[:, 1]) / np.maximum(ln, 1e-6) > 0.99).any():
                ok = False
                break
        if not ok:
            continue
        cap = tp.read_text().splitlines()[0].split("#")[0].strip()
        for side_i, (ai, ti) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
            ankles.append(w[:, ai].astype(np.float32))
            toes.append(w[:, ti].astype(np.float32))
            lens.append(len(w))
            sides.append(side_i)
            caps.append(cap)
    # Encode CLIP text embeddings once
    text_embs = []
    with torch.no_grad():
        for i in range(0, len(caps), 64):
            tok = clip.tokenize(caps[i:i+64], truncate=True).to(device)
            text_embs.append(clip_model.encode_text(tok).float().cpu())
    text_embs = torch.cat(text_embs, dim=0)
    return {"ankles": ankles, "toes": toes, "lens": lens, "sides": sides, "text": text_embs, "caps": caps}


def compute_feature_stats(ds):
    """Compute 15D geometry encoder feature mean/sd strictly from training split."""
    feats = []
    for a, t in zip(ds["ankles"][:400], ds["toes"][:400]):
        at = torch.from_numpy(a)
        tt = torch.from_numpy(t)
        d = tt - at
        ln = torch.linalg.vector_norm(d, dim=-1, keepdim=True).clamp_min(1e-6)
        dn = d / ln
        up = torch.zeros_like(dn); up[:, 1] = 1.0
        n = up - (up * dn).sum(-1, keepdim=True) * dn
        n = n / torch.linalg.vector_norm(n, dim=-1, keepdim=True).clamp_min(1e-6)
        pitch = torch.asin(dn[:, 1:2].clamp(-1, 1))
        vel = (at[1:, [0, 2]] - at[:-1, [0, 2]]) * FPS
        vel = torch.cat([vel[:1], vel], dim=0)
        f = torch.cat([at, tt, dn, n, pitch, vel], dim=-1)
        feats.append(f)
    all_f = torch.cat(feats, dim=0)
    return all_f.mean(0), all_f.std(0).clamp_min(1e-3)


def make_batch(ds, idxs, device):
    max_t = max(ds["lens"][i] for i in idxs)
    B = len(idxs)
    ank = torch.zeros(B, max_t, 3, device=device)
    toe = torch.zeros(B, max_t, 3, device=device)
    for bi, i in enumerate(idxs):
        L = ds["lens"][i]
        ank[bi, :L] = torch.from_numpy(ds["ankles"][i]).to(device)
        toe[bi, :L] = torch.from_numpy(ds["toes"][i]).to(device)
    lens = torch.tensor([ds["lens"][i] for i in idxs], dtype=torch.long, device=device)
    sides = torch.tensor([ds["sides"][i] for i in idxs], dtype=torch.long, device=device)
    text = ds["text"][idxs].to(device)
    return ank, toe, lens, sides, text


def evaluate_model(model, val_ds, device, rigid_transform=None, y_offset=0.0):
    """Evaluate held-out val metrics: -logZ/frame, KL, prior CE (correct vs shuffled text), occupancy, entropy, height/vel."""
    model.eval()
    n = len(val_ds["lens"])
    tmat = classify_contact_transitions(torch.arange(7, device=device)[:, None], torch.arange(7, device=device)[None, :])
    sup_ids = torch.tensor([1, 1, 1, 1, 1, 2, 2], device=device)

    tot_frames = 0.0
    tot_neg_logz = 0.0
    tot_kl = 0.0
    tot_ent = 0.0
    tot_prior_ce_cor = 0.0
    tot_prior_ce_shf = 0.0
    occ_counts = np.zeros(7, dtype=np.float64)
    tc_counts = np.zeros(3, dtype=np.float64)
    stick_spds, g_heights = [], []

    with torch.no_grad():
        for start in range(0, n, 32):
            idxs = list(range(start, min(start + 32, n)))
            ank, toe, lens, sides, text = make_batch(val_ds, idxs, device)
            if rigid_transform == "translate_x2":
                ank = ank.clone(); toe = toe.clone()
                ank[..., 0] += 2.0; toe[..., 0] += 2.0
            elif rigid_transform == "yaw90":
                ank = torch.stack([-ank[..., 2], ank[..., 1], ank[..., 0]], dim=-1)
                toe = torch.stack([-toe[..., 2], toe[..., 1], toe[..., 0]], dim=-1)
            if y_offset != 0.0:
                ank = ank.clone(); toe = toe.clone()
                ank[..., 1] += y_offset; toe[..., 1] += y_offset

            _, diag = model.posterior_terms(ank, toe, lens, sides, text, geometry_draws=1 if model.mode != "C_det_smpl_mean" else 1)
            tot_neg_logz += float(diag["neg_logz"].sum().item())
            tot_kl += float(diag["geometry_kl"].sum().item())
            tot_frames += float(lens.sum().item())

            g = diag["geometry"][0]
            init_lp, edge_lp = diag["init_log_p"], diag["edge_log_p"]
            f_ll, e_ll = diag["frame_ll"], diag["edge_ll"]
            gamma, xi = exact_edge_marginals(init_lp, f_ll, edge_lp + e_ll, lens)
            # Posterior entropy & occupancy
            B, T = ank.shape[:2]
            valid = torch.arange(T, device=device)[None] < lens[:, None]
            ent = -(gamma * gamma.clamp_min(1e-12).log()).sum(-1)
            tot_ent += float((ent * valid).sum().item())

            # Prior CE (correct text vs shuffled text)
            valid_e = torch.arange(T - 1, device=device)[None] < (lens[:, None] - 1)
            ce_cor = -(gamma[:, 0] * init_lp).sum(-1) - ((xi * edge_lp).sum((-1, -2)) * valid_e).sum(-1)
            tot_prior_ce_cor += float(ce_cor.sum().item())
            text_shf = text.roll(1, dims=0)
            init_shf, edge_shf = model.contact_prior(text_shf, g, sides, T)
            ce_shf = -(gamma[:, 0] * init_shf).sum(-1) - ((xi * edge_shf).sum((-1, -2)) * valid_e).sum(-1)
            tot_prior_ce_shf += float(ce_shf.sum().item())

            # MAP state metrics (sliced to valid length [:L] to avoid padded zero-length feet)
            st_map = gamma.argmax(-1)
            for bi in range(B):
                L = int(lens[bi].item())
                pts_bi = support_point_positions(ank[bi:bi+1, :L], toe[bi:bi+1, :L], g[bi:bi+1])[0]  # [L, 3, 3]
                sq = st_map[bi, :L]
                occ_counts += np.bincount(sq.cpu().numpy(), minlength=7)
                if L > 1:
                    tc = tmat[sq[:-1], sq[1:]]
                    tc_counts += np.bincount(tc.cpu().numpy(), minlength=3)
                    sp_e = sup_ids[sq[1:]]
                    v = torch.linalg.vector_norm(
                        (pts_bi[1:L, :, [0, 2]] - pts_bi[:L-1, :, [0, 2]])[torch.arange(L - 1, device=device), sp_e] * FPS,
                        dim=-1,
                    ) * 100.0
                    sm = tc == STICK
                    if sm.any():
                        stick_spds.append(v[sm].cpu().numpy())
                cm = sq > 0
                if cm.any():
                    h = pts_bi[:L][torch.arange(L, device=device), sup_ids[sq], 1]
                    g_heights.append(h[cm].cpu().numpy())

    occ = occ_counts / max(occ_counts.sum(), 1.0)
    tc_frac = tc_counts / max(tc_counts.sum(), 1.0)
    ss = np.concatenate(stick_spds) if stick_spds else np.array([0.0])
    gh = np.concatenate(g_heights) if g_heights else np.array([0.0])
    return {
        "neg_logz_per_frame": float(tot_neg_logz / max(tot_frames, 1.0)),
        "kl_per_foot": float(tot_kl / max(n, 1)),
        "entropy_per_frame": float(tot_ent / max(tot_frames, 1.0)),
        "prior_ce_correct_per_frame": float(tot_prior_ce_cor / max(tot_frames, 1.0)),
        "prior_ce_shuffled_per_frame": float(tot_prior_ce_shf / max(tot_frames, 1.0)),
        "prior_text_advantage": float((tot_prior_ce_shf - tot_prior_ce_cor) / max(tot_frames, 1.0)),
        "state_occ_pct": [float(x * 100.0) for x in occ],
        "STICK_pct": float(tc_frac[STICK] * 100.0),
        "SLIDE_pct": float(tc_frac[SLIDE] * 100.0),
        "FREE_pct": float(tc_frac[FREE] * 100.0),
        "map_stick_speed_cm_s_mean": float(ss.mean()),
        "map_stick_speed_cm_s_sd": float(ss.std()),
        "map_contact_height_m_mean": float(gh.mean()),
        "map_contact_height_m_sd": float(gh.std()),
        "fitted_scales": {k: float(v.item()) for k, v in model.scales().items()},
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("Loading CLIP and HumanML3D train/val datasets...", flush=True)
    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()
    train_ds = load_split_dataset("train.txt", N_TRAIN_MOTIONS, clip_model, device)
    val_ds = load_split_dataset("val.txt", N_VAL_MOTIONS, clip_model, device)
    del clip_model
    torch.cuda.empty_cache()

    feat_mean, feat_sd = compute_feature_stats(train_ds)
    smpl_mean, smpl_cov, _, anatomy = load_smpl_buffers()
    print(f"Train feet={len(train_ds['lens'])}, Val feet={len(val_ds['lens'])}", flush=True)

    all_results = {"configs": {}, "summary": {}}
    for mode in MODES:
        all_results["configs"][mode] = {}
        for seed in SEEDS:
            seed_all(seed)
            t0 = time.time()
            model = ContactModelABC(mode, feat_mean, feat_sd, smpl_mean, smpl_cov).to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
            rng = np.random.default_rng(seed)
            n_tr = len(train_ds["lens"])
            curve = []
            for step in range(1, N_STEPS + 1):
                idxs = rng.integers(0, n_tr, size=BATCH_SIZE).tolist()
                ank, toe, lens, sides, text = make_batch(train_ds, idxs, device)
                model.train()
                opt.zero_grad(set_to_none=True)
                loss, diag = model.posterior_terms(ank, toe, lens, sides, text, omega_weak=OMEGA_WEAK)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                if step in (1, 100, 200, 400):
                    curve.append({"step": step, "loss": float(loss.item()), "kl": float(diag["geometry_kl"].mean().item())})

            train_s = time.time() - t0
            ck_path = CKPT_DIR / f"{mode}_seed{seed}.pt"
            torch.save({"mode": mode, "seed": seed, "state_dict": model.state_dict()}, ck_path)

            ev_base = evaluate_model(model, val_ds, device)
            ev_tx = evaluate_model(model, val_ds, device, rigid_transform="translate_x2")
            ev_yaw = evaluate_model(model, val_ds, device, rigid_transform="yaw90")
            ev_yp = evaluate_model(model, val_ds, device, y_offset=0.02)
            ev_ym = evaluate_model(model, val_ds, device, y_offset=-0.02)

            res = {
                "seed": seed,
                "trainable_params": n_params,
                "train_time_s": train_s,
                "ckpt_path": str(ck_path),
                "curve": curve,
                "val": ev_base,
                "invariance_translate_x2_nlz_diff": abs(ev_tx["neg_logz_per_frame"] - ev_base["neg_logz_per_frame"]),
                "invariance_yaw90_nlz_diff": abs(ev_yaw["neg_logz_per_frame"] - ev_base["neg_logz_per_frame"]),
                "y_plus_2cm_stick_pct": ev_yp["STICK_pct"],
                "y_minus_2cm_stick_pct": ev_ym["STICK_pct"],
            }
            all_results["configs"][mode][f"seed{seed}"] = res
            print(f"[{mode:18s} s={seed}] params={n_params:,} {train_s:4.1f}s | -logZ/f={ev_base['neg_logz_per_frame']:.3f} | "
                  f"KL={ev_base['kl_per_foot']:.3f} | priorCE={ev_base['prior_ce_correct_per_frame']:.3f} "
                  f"(adv={ev_base['prior_text_advantage']:+.4f}) | STICK={ev_base['STICK_pct']:.1f}% | "
                  f"d_tx={res['invariance_translate_x2_nlz_diff']:.2e} d_yaw={res['invariance_yaw90_nlz_diff']:.2e}", flush=True)

        # Aggregate across 3 seeds
        vals = [all_results["configs"][mode][f"seed{s}"] for s in SEEDS]
        all_results["summary"][mode] = {
            "trainable_params": vals[0]["trainable_params"],
            "mean_train_time_s": float(np.mean([v["train_time_s"] for v in vals])),
            "neg_logz_per_frame_mean_sd": [float(np.mean([v["val"]["neg_logz_per_frame"] for v in vals])), float(np.std([v["val"]["neg_logz_per_frame"] for v in vals]))],
            "kl_per_foot_mean_sd": [float(np.mean([v["val"]["kl_per_foot"] for v in vals])), float(np.std([v["val"]["kl_per_foot"] for v in vals]))],
            "prior_ce_correct_mean_sd": [float(np.mean([v["val"]["prior_ce_correct_per_frame"] for v in vals])), float(np.std([v["val"]["prior_ce_correct_per_frame"] for v in vals]))],
            "prior_text_adv_mean_sd": [float(np.mean([v["val"]["prior_text_advantage"] for v in vals])), float(np.std([v["val"]["prior_text_advantage"] for v in vals]))],
            "STICK_pct_mean_sd": [float(np.mean([v["val"]["STICK_pct"] for v in vals])), float(np.std([v["val"]["STICK_pct"] for v in vals]))],
            "FREE_pct_mean_sd": [float(np.mean([v["val"]["FREE_pct"] for v in vals])), float(np.std([v["val"]["FREE_pct"] for v in vals]))],
            "map_stick_speed_cm_s_mean_sd": [float(np.mean([v["val"]["map_stick_speed_cm_s_mean"] for v in vals])), float(np.std([v["val"]["map_stick_speed_cm_s_mean"] for v in vals]))],
            "map_contact_height_m_mean_sd": [float(np.mean([v["val"]["map_contact_height_m_mean"] for v in vals])), float(np.std([v["val"]["map_contact_height_m_mean"] for v in vals]))],
            "stick_speed_sd_fitted_mean": float(np.mean([v["val"]["fitted_scales"]["stick_speed_sd"] for v in vals])),
            "contact_height_sd_fitted_mean": float(np.mean([v["val"]["fitted_scales"]["contact_height_sd"] for v in vals])),
            "invariance_translate_x2_mean": float(np.mean([v["invariance_translate_x2_nlz_diff"] for v in vals])),
            "invariance_yaw90_mean": float(np.mean([v["invariance_yaw90_nlz_diff"] for v in vals])),
            "y_plus_2cm_stick_pct_mean": float(np.mean([v["y_plus_2cm_stick_pct"] for v in vals])),
            "y_minus_2cm_stick_pct_mean": float(np.mean([v["y_minus_2cm_stick_pct"] for v in vals])),
        }

    (OUT_DIR / "abc_results.json").write_text(json.dumps(all_results, indent=2) + "\n")
    print("\n=== FIXED-GEOMETRY STANDALONE CAMPAIGN COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
