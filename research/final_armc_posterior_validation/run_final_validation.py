"""Final upstream Arm C vs. P3 complete learned-posterior validation on the 64-motion HumanML3D panel.

Evaluates the FULL learned posterior q_phi(s | x0, m, g) using each checkpoint's own learned
transition probabilities and physical observation likelihoods (NO uniform transitions).
No model retraining, no diffusion generation, no likelihood refitting.
"""

import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import clip
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.foot_contact.geometry import FPS, foot_frame, flat_ankle_to_toe_angle, support_point_positions
from models.foot_contact.semantics import STICK, SLIDE, FREE, classify_contact_transitions
from research.fixed_geometry_contact.models_abc import ContactModelABC, load_smpl_buffers
from research.region_balanced_contact_training.chain_fast import marginals
from utils.motion_process import recover_from_ric

OUT_DIR = ROOT / "research" / "final_armc_posterior_validation"
FIG_DIR = OUT_DIR / "figures"

P3_CKPT = Path("/disk4/jaehoon/physmard_verified_20261217/P3/posterior_update_64.pt")
ARMC_S1_CKPT = Path("/disk3/jaehoon/full_dataset_frozen_20261221/C_frozen_stage1_best_3407.pt")
ARMC_S2_CKPT = Path("/disk3/jaehoon/full_dataset_frozen_20261221/C_frozen_stage2_best_3407.pt")
AE_CKPT = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
REF_NPZ = Path("/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz")
AE_NPZ = Path("/disk4/jaehoon/physmard_verified_20261217/generated/AE_reconstruction/generated_dev_panel_256.npz")
SEL_PANEL = ROOT / "research" / "physical-likelihood-transfer" / "selected_panel.json"
TRAIN_MEAN = Path("/disk4/jaehoon/HumanML3D/Mean.npy")
TRAIN_STD = Path("/disk4/jaehoon/HumanML3D/Std.npy")

L_ANK, L_TOE, R_ANK, R_TOE = 7, 10, 8, 11
CANON_SUP = [1, 1, 1, 1, 1, 2, 2]
GROUP_PHYS = np.array([0, 1, 2, 1, 2, 1, 2])
TMAT_NP = classify_contact_transitions(torch.arange(7)[:, None], torch.arange(7)[None, :]).numpy()


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_panel_64():
    sel = json.loads(SEL_PANEL.read_text())
    p_idxs = [m["panel_index"] for m in sel["motions"]]
    ref = np.load(REF_NPZ, allow_pickle=True)
    ae = np.load(AE_NPZ, allow_pickle=True)
    mean67 = np.load(TRAIN_MEAN)[:67].astype(np.float32)
    std67 = np.load(TRAIN_STD)[:67].astype(np.float32)

    idx_map = {int(pi): i for i, pi in enumerate(ref["panel_indices"])}
    ae_map = {int(pi): i for i, pi in enumerate(ae["panel_indices"])}

    items = []
    for meta in sel["motions"]:
        pi = int(meta["panel_index"])
        ri, ai = idx_map[pi], ae_map[pi]
        assert str(ref["motion_ids"][ri]) == meta["motion_id"]
        assert str(ae["motion_ids"][ai]) == meta["motion_id"]
        L = int(ref["lengths"][ri])
        rec_raw = ref["normalized_motions"][ri, :L] * std67 + mean67
        ae_raw = ae["normalized_motions"][ai, :L] * std67 + mean67
        w_rec = recover_from_ric(torch.from_numpy(rec_raw).unsqueeze(0).float(), 22)[0].numpy()
        w_ae = recover_from_ric(torch.from_numpy(ae_raw).unsqueeze(0).float(), 22)[0].numpy()
        items.append({
            "panel_index": pi,
            "motion_id": meta["motion_id"],
            "category": meta["category"],
            "caption": str(ref["captions"][ri]),
            "length": L,
            "rec_world": w_rec,
            "ae_world": w_ae,
        })
    return items


@torch.no_grad()
def run_posterior_one_input(model, is_p3, world, length, text_emb, device):
    """Compute exact full learned posterior q_phi(s|x0, m, g) for L & R feet of one motion."""
    L = length
    sc = {k: float(v.item()) for k, v in model.scales().items()}
    sup_ids = torch.tensor(CANON_SUP, device=device)
    state_idx = torch.arange(7, device=device)
    air_m = (state_idx == 0)
    flat_m = (state_idx == 1) | (state_idx == 2)
    tmat = classify_contact_transitions(state_idx[:, None], state_idx[None, :])

    res_feet = []
    for side_i, (ai, ti) in enumerate(((L_ANK, L_TOE), (R_ANK, R_TOE))):
        ank = torch.from_numpy(world[:, ai]).float().to(device).unsqueeze(0)  # [1, L, 3]
        toe = torch.from_numpy(world[:, ti]).float().to(device).unsqueeze(0)
        lens = torch.tensor([L], dtype=torch.long, device=device)
        sd_t = torch.tensor([side_i], dtype=torch.long, device=device)
        if is_p3:
            q_mu, _ = model.geometry_encoder(ank, toe, lens, sd_t)
            g = q_mu  # deterministic posterior geometry mean
        else:
            g = model.smpl_mean[sd_t]
        f_ll, e_ll = model.compatibility(ank, toe, g, lens)
        ini, edge = model.contact_prior(text_emb, g, sd_t, L)
        gamma, xi = marginals(ini, f_ll, edge + e_ll, lens)

        # Observation decomposition (exact)
        pts = support_point_positions(ank, toe, g)[0]  # [L, 3, 3]
        _, _, _, pit = foot_frame(ank, toe)
        pit = pit[0, :, 0]  # [L]
        flat_tgt = flat_ankle_to_toe_angle(g)[0]
        h_s = pts[:, sup_ids, 1]  # [L, 7]
        v_xy = (pts[1:] - pts[:-1])[:, :, [0, 2]] * FPS  # [L-1, 3, 2]
        v_spd = torch.linalg.vector_norm(v_xy, dim=-1)  # [L-1, 3]
        v_spd_s = v_spd[:, sup_ids]  # [L-1, 7]

        # Separate NLL contributions under posterior marginals
        from torch.distributions import Normal
        h_nll_s = -torch.where(air_m[None], Normal(sc["air_height_mean"], sc["air_height_sd"]).log_prob(h_s),
                               Normal(0.0, sc["contact_height_sd"]).log_prob(h_s))
        p_nll_s = -torch.where(flat_m[None], Normal(flat_tgt, sc["flat_pitch_sd"]).log_prob(pit[:, None]),
                               Normal(sc["other_pitch_mean"], sc["other_pitch_sd"]).log_prob(pit[:, None]))
        h_nll = float((gamma[0] * h_nll_s).sum(-1).mean().item())
        p_nll = float((gamma[0] * p_nll_s).sum(-1).mean().item())
        v_nll = float(-(xi[0] * e_ll[0]).sum((-1, -2)).mean().item()) if L > 1 else 0.0

        res_feet.append({
            "gamma": gamma[0].cpu().numpy(),
            "xi": xi[0].cpu().numpy(),
            "h_s": h_s.cpu().numpy(),
            "pit": pit.cpu().numpy(),
            "flat_tgt": float(flat_tgt.item()),
            "v_spd_s": v_spd_s.cpu().numpy(),
            "h_nll": h_nll,
            "p_nll": p_nll,
            "v_nll": v_nll,
        })
    return res_feet, sc


def summarize_foot(rf):
    g = rf["gamma"]  # [L, 7]
    x = rf["xi"]     # [L-1, 7, 7]
    L = len(g)
    occ7 = g.mean(axis=0)
    ent = float(-(g * np.log(np.clip(g, 1e-12, 1.0))).sum(-1).mean())
    p_gr = 1.0 - g[:, 0]
    p_flat = g[:, 1:3].sum(-1)
    p_ant = g[:, 3:7].sum(-1)
    mp = g.argmax(-1)
    gr_bin = (mp > 0).astype(int)
    on_cnt = int(((gr_bin[1:] == 1) & (gr_bin[:-1] == 0)).sum()) if L > 1 else 0
    off_cnt = int(((gr_bin[1:] == 0) & (gr_bin[:-1] == 1)).sum()) if L > 1 else 0

    # Transition class occupancy (exact from xi)
    t_occ = np.zeros(3)
    if L > 1:
        for cid in (STICK, SLIDE, FREE):
            t_occ[cid] = float((x * (TMAT_NP == cid)[None]).sum())
        t_occ /= max(t_occ.sum(), 1e-12)

    # Durations (binary & physical_3)
    def _dur(seq):
        cuts = np.r_[0, np.where(np.diff(seq) != 0)[0] + 1, len(seq)]
        ds = np.diff(cuts)
        return float(np.median(ds)), float((ds <= 3).mean())
    bin_med, bin_le3 = _dur(gr_bin)
    phys_med, phys_le3 = _dur(GROUP_PHYS[mp])

    # Grounded height, penetration (h < 0), and posterior-weighted STICK speed
    gr_w = 1.0 - g[:, 0]
    h_gr = (g[:, 1:] * rf["h_s"][:, 1:]).sum(-1) / np.maximum(gr_w, 1e-8)
    pen_mask = rf["h_s"][:, 1:] < 0.0
    pen_rate = float((g[:, 1:] * pen_mask).sum() / max(g[:, 1:].sum(), 1e-8))
    pen_depth_mm = float((g[:, 1:] * np.maximum(-rf["h_s"][:, 1:], 0.0)).sum() / max(g[:, 1:].sum(), 1e-8) * 1000.0)
    mean_h_gr_mm = float((g[:, 1:] * rf["h_s"][:, 1:]).sum() / max(g[:, 1:].sum(), 1e-8) * 1000.0)

    stk_spd_cm, stk_gt5, stk_gt10 = 0.0, 0.0, 0.0
    if L > 1:
        w_stk = (x * (TMAT_NP == STICK)[None]).sum(axis=1)  # [L-1, 7]
        ws = w_stk.sum()
        if ws > 1e-6:
            v = rf["v_spd_s"] * 100.0  # cm/s
            stk_spd_cm = float((w_stk * v).sum() / ws)
            stk_gt5 = float((w_stk * (v > 5.0)).sum() / ws)
            stk_gt10 = float((w_stk * (v > 10.0)).sum() / ws)

    return {
        "grounded": float(p_gr.mean()),
        "flat": float(p_flat.mean()),
        "anterior": float(p_ant.mean()),
        "entropy": ent,
        "stick_occ": float(t_occ[STICK]),
        "slide_occ": float(t_occ[SLIDE]),
        "free_occ": float(t_occ[FREE]),
        "onset_per_100f": float(100.0 * on_cnt / max(L - 1, 1)),
        "offset_per_100f": float(100.0 * off_cnt / max(L - 1, 1)),
        "bin_med_f": bin_med,
        "bin_le3": bin_le3,
        "phys_med_f": phys_med,
        "phys_le3": phys_le3,
        "h_nll": rf["h_nll"],
        "p_nll": rf["p_nll"],
        "v_nll": rf["v_nll"],
        "mean_h_gr_mm": mean_h_gr_mm,
        "pen_rate": pen_rate,
        "pen_depth_mm": pen_depth_mm,
        "stk_spd_cm": stk_spd_cm,
        "stk_gt5": stk_gt5,
        "stk_gt10": stk_gt10,
        "occ7": occ7.tolist(),
    }


def collect_residuals(raw_list, sc):
    """Collect posterior-weighted empirical observations & standardized residuals for distribution validation."""
    out = {k: {"x": [], "w": []} for k in ("contact_h", "air_h", "flat_pit", "other_pit", "stick_v", "slide_v", "free_v")}
    for rf in raw_list:
        g, x = rf["gamma"], rf["xi"]
        # Heights
        out["air_h"]["x"].append(rf["h_s"][:, 0]); out["air_h"]["w"].append(g[:, 0])
        out["contact_h"]["x"].append(rf["h_s"][:, 1:].ravel()); out["contact_h"]["w"].append(g[:, 1:].ravel())
        # Pitch
        rel_p = rf["pit"] - rf["flat_tgt"]
        out["flat_pit"]["x"].append(rel_p); out["flat_pit"]["w"].append(g[:, 1:3].sum(-1))
        out["other_pit"]["x"].append(rf["pit"]); out["other_pit"]["w"].append(np.concatenate([g[:, :1], g[:, 3:]], axis=-1).sum(-1))
        if len(x) > 0:
            v = rf["v_spd_s"]
            for cid, key in ((STICK, "stick_v"), (SLIDE, "slide_v"), (FREE, "free_v")):
                w = (x * (TMAT_NP == cid)[None]).sum(axis=1)
                out[key]["x"].append(v.ravel()); out[key]["w"].append(w.ravel())

    params = {
        "contact_h": ("gauss", 0.0, sc["contact_height_sd"]),
        "air_h": ("gauss", sc["air_height_mean"], sc["air_height_sd"]),
        "flat_pit": ("gauss", 0.0, sc["flat_pitch_sd"]),
        "other_pit": ("gauss", sc["other_pitch_mean"], sc["other_pitch_sd"]),
        "stick_v": ("rayleigh", 0.0, sc["stick_speed_sd"]),
        "slide_v": ("rayleigh", 0.0, sc["slide_speed_sd"]),
        "free_v": ("rayleigh", 0.0, sc["free_speed_sd"]),
    }
    stats = {}
    arrays = {}
    for k, d in out.items():
        xv = np.concatenate(d["x"]); wv = np.concatenate(d["w"])
        wv = wv / max(wv.sum(), 1e-12)
        kind, mu, sd = params[k]
        mean_emp = float(np.dot(wv, xv))
        sd_emp = float(np.sqrt(np.dot(wv, (xv - mean_emp) ** 2)))
        if kind == "gauss":
            z = (xv - mu) / sd
            cov95 = float(wv[np.abs(z) <= 2.0].sum())
            z_mean = float(np.dot(wv, z))
            z_sd = float(np.sqrt(np.dot(wv, (z - z_mean) ** 2)))
        else:
            cdf = -np.expm1(-0.5 * (xv / sd) ** 2)
            cov95 = float(wv[cdf <= 0.954499736].sum())
            z_mean = float(np.dot(wv, xv / sd))
            z_sd = float(np.sqrt(np.dot(wv, (xv / sd) ** 2) / 2.0))
        stats[k] = {"mean_emp": mean_emp, "sd_emp": sd_emp, "mu_fit": mu, "sd_fit": sd,
                    "std_mean": z_mean, "std_sd": z_sd, "cov95_45": cov95}
        arrays[k] = (xv, wv, kind, mu, sd)
    return stats, arrays


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    items = load_panel_64()
    print(f"Loaded exact 64-motion HumanML3D panel ({len(items)} motions).", flush=True)
    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()
    with torch.no_grad():
        caps = [it["caption"] for it in items]
        t_embs = clip_model.encode_text(clip.tokenize(caps, truncate=True).to(device)).float()

    mean, cov, _, _ = load_smpl_buffers()
    # Load P3 (strictly checking 0 unexpected keys)
    ck_p3 = torch.load(P3_CKPT, map_location="cpu", weights_only=False)
    m_p3 = ContactModelABC("A_learned", torch.zeros(15), torch.ones(15), mean, cov).to(device)
    miss, unexp = m_p3.load_state_dict(ck_p3["state_dict"], strict=False)
    assert unexp == [], f"Unexpected keys in P3: {unexp}"
    m_p3.eval()

    # Load Arm C Stage I (complete learned posterior)
    ck_c = torch.load(ARMC_S1_CKPT, map_location="cpu", weights_only=False)
    m_c = ContactModelABC("C_det_smpl_mean", torch.zeros(15), torch.ones(15), mean, cov).to(device)
    m_c.load_state_dict(ck_c["state_dict"], strict=True)
    m_c.eval()

    raw_store = {}
    per_motion_rows = []
    agg_store = {}
    shared_state_rows = {"rec": defaultdict(list), "ae": defaultdict(list)}

    for mname, model, is_p3 in (("P3", m_p3, True), ("ArmC", m_c, False)):
        for inp_key, world_field in (("rec", "rec_world"), ("ae", "ae_world")):
            raw_list = []
            sum_list = []
            for i, it in enumerate(items):
                rf2, sc = run_posterior_one_input(model, is_p3, it[world_field], it["length"], t_embs[i:i + 1], device)
                raw_list.extend(rf2)
                s_l, s_r = summarize_foot(rf2[0]), summarize_foot(rf2[1])
                row = {"model": mname, "input": inp_key, "motion_id": it["motion_id"],
                       "panel_index": it["panel_index"], "category": it["category"], "length": it["length"]}
                for k in s_l:
                    if k != "occ7":
                        row[k] = 0.5 * (s_l[k] + s_r[k])
                sum_list.append(row)
                per_motion_rows.append(row)
            raw_store[(mname, inp_key)] = (raw_list, sc)
            agg = {k: float(np.mean([r[k] for r in sum_list])) for k in sum_list[0]
                   if k not in ("model", "input", "motion_id", "panel_index", "category", "length")}
            agg["occ7"] = np.mean([r["occ7"] for rf in raw_list for r in [summarize_foot(rf)]], axis=0).tolist()
            agg_store[f"{mname}_{inp_key}"] = agg
            print(f"[{mname:4s} {inp_key:3s}] gr={agg['grounded']:.3f} stk/sld/fre={agg['stick_occ']:.3f}/{agg['slide_occ']:.3f}/{agg['free_occ']:.3f} | "
                  f"stk_v={agg['stk_spd_cm']:.2f}cm/s (>5={agg['stk_gt5']*100:.1f}%) pen={agg['pen_rate']*100:.1f}%({agg['pen_depth_mm']:.1f}mm) | "
                  f"ent={agg['entropy']:.3f} h/p/v_nll={agg['h_nll']:.2f}/{agg['p_nll']:.2f}/{agg['v_nll']:.2f}", flush=True)

    # Recorded <-> AE consistency (TV, MAP agreement) per model
    consistency = {}
    for mname in ("P3", "ArmC"):
        rr, _ = raw_store[(mname, "rec")]
        ra, _ = raw_store[(mname, "ae")]
        tvs, map_eq, bin_eq = [], [], []
        for a, b in zip(rr, ra):
            tvs.append(float(0.5 * np.abs(a["gamma"] - b["gamma"]).sum(-1).mean()))
            map_eq.append(float((a["gamma"].argmax(-1) == b["gamma"].argmax(-1)).mean()))
            bin_eq.append(float(((a["gamma"].argmax(-1) > 0) == (b["gamma"].argmax(-1) > 0)).mean()))
        consistency[mname] = {"rec_vs_ae_gamma_tv": float(np.mean(tvs)),
                              "rec_vs_ae_map_agree": float(np.mean(map_eq)),
                              "rec_vs_ae_binary_agree": float(np.mean(bin_eq))}
        print(f"[Consistency {mname:4s} rec<->ae] tv={consistency[mname]['rec_vs_ae_gamma_tv']:.4f} "
              f"map_eq={consistency[mname]['rec_vs_ae_map_agree']*100:.1f}% bin_eq={consistency[mname]['rec_vs_ae_binary_agree']*100:.1f}%", flush=True)

    # Shared-state physical comparison: evaluate Arm C and P3 kinematics under P3-recorded contact assignment!
    shared_cmp = {}
    for mname in ("P3", "ArmC"):
        r_ref, _ = raw_store[("P3", "rec")]
        r_mod, _ = raw_store[(mname, "rec")]
        stk_v, h_gr, pen = [], [], []
        for rf0, rfm in zip(r_ref, r_mod):
            g0, x0 = rf0["gamma"], rf0["xi"]
            w_stk = (x0 * (TMAT_NP == STICK)[None]).sum(axis=1)
            if w_stk.sum() > 1e-6:
                stk_v.append(float((w_stk * rfm["v_spd_s"] * 100.0).sum() / w_stk.sum()))
            wg = g0[:, 1:].sum()
            if wg > 1e-6:
                h_gr.append(float((g0[:, 1:] * rfm["h_s"][:, 1:] * 1000.0).sum() / wg))
                pen.append(float((g0[:, 1:] * (rfm["h_s"][:, 1:] < 0)).sum() / wg))
        shared_cmp[f"{mname}_on_P3_rec_states"] = {
            "stk_spd_cm": float(np.mean(stk_v)),
            "mean_h_gr_mm": float(np.mean(h_gr)),
            "pen_rate": float(np.mean(pen)),
        }
    print("Shared-state (on P3 rec states):", json.dumps(shared_cmp, indent=2), flush=True)

    # Category-specific breakdown (Arm C rec vs P3 rec)
    cat_bk = {}
    for cat in sorted({r["category"] for r in per_motion_rows}):
        cat_bk[cat] = {}
        for mname in ("P3", "ArmC"):
            rs = [r for r in per_motion_rows if r["model"] == mname and r["input"] == "rec" and r["category"] == cat]
            cat_bk[cat][mname] = {k: float(np.mean([r[k] for r in rs])) for k in ("grounded", "stick_occ", "slide_occ", "free_occ", "stk_spd_cm", "pen_rate", "entropy")}

    # Distribution validation stats + overlays & Q-Q plots for Arm C (rec vs AE)
    dist_c_rec, arr_c_rec = collect_residuals(*raw_store[("ArmC", "rec")])
    dist_c_ae, arr_c_ae = collect_residuals(*raw_store[("ArmC", "ae")])
    dist_p3_rec, _ = collect_residuals(*raw_store[("P3", "rec")])

    # Save CSVs
    with open(OUT_DIR / "per_motion_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_motion_rows[0].keys()))
        w.writeheader(); w.writerows(per_motion_rows)

    agg_rows = []
    for k, v in agg_store.items():
        r = {"key": k}; r.update({a: b for a, b in v.items() if a != "occ7"}); agg_rows.append(r)
    with open(OUT_DIR / "aggregate_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader(); w.writerows(agg_rows)

    # Save manifest & summary JSON
    manifest = {
        "checkpoints": {
            "P3": {"path": str(P3_CKPT), "sha256": sha256(P3_CKPT), "missing_expected": miss},
            "ArmC_Stage1": {"path": str(ARMC_S1_CKPT), "sha256": sha256(ARMC_S1_CKPT)},
            "ArmC_Stage2": {"path": str(ARMC_S2_CKPT), "sha256": sha256(ARMC_S2_CKPT)},
            "AE": {"path": str(AE_CKPT), "sha256": sha256(AE_CKPT)},
        },
        "panel": {"path": str(SEL_PANEL), "n_motions": len(items),
                  "motion_ids": [it["motion_id"] for it in items]},
        "scales": {
            "P3": {k: float(v.item()) for k, v in m_p3.scales().items()},
            "ArmC": {k: float(v.item()) for k, v in m_c.scales().items()},
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (OUT_DIR / "results.json").write_text(json.dumps({
        "aggregate": agg_store, "consistency_rec_ae": consistency,
        "shared_state": shared_cmp, "by_category_rec": cat_bk,
        "distribution_stats": {"ArmC_rec": dist_c_rec, "ArmC_ae": dist_c_ae, "P3_rec": dist_p3_rec},
    }, indent=2) + "\n")

    # Figures
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.8))
    rng = np.random.default_rng(0)
    keys = ["contact_h", "air_h", "flat_pit", "stick_v"]
    titles = ["Contact Height (m)", "Airborne Height (m)", "Flat Rel Pitch (rad)", "STICK Speed (m/s)"]
    for col, (k, ttl) in enumerate(zip(keys, titles)):
        xr, wr, kind, mu, sd = arr_c_rec[k]
        xa, wa, _, _, _ = arr_c_ae[k]
        sr = rng.choice(xr, size=min(10000, len(xr)), p=wr)
        sa = rng.choice(xa, size=min(10000, len(xa)), p=wa)
        lo, hi = np.quantile(sr, [0.005, 0.995])
        ax = axes[0, col]
        ax.hist(np.clip(sr, lo, hi), bins=45, density=True, alpha=0.45, color="#1f77b4", label="Recorded")
        ax.hist(np.clip(sa, lo, hi), bins=45, density=True, alpha=0.45, color="#ff7f0e", label="AE recon")
        xs = np.linspace(max(lo, 1e-4) if kind == "rayleigh" else lo, hi, 200)
        ys = (xs / (sd * sd)) * np.exp(-0.5 * (xs / sd) ** 2) if kind == "rayleigh" else norm.pdf(xs, mu, sd)
        ax.plot(xs, ys, "k--", lw=1.4, label="Arm C fit")
        ax.set_title(ttl, fontsize=9); ax.grid(alpha=0.25)
        if col == 0:
            ax.legend(fontsize=7, frameon=False)
        # PIT Q-Q
        axq = axes[1, col]
        qs = np.linspace(0.01, 0.99, 99)
        for lbl, samp, c in (("Rec", sr, "#1f77b4"), ("AE", sa, "#ff7f0e")):
            cdf = (-np.expm1(-0.5 * (samp / sd) ** 2)) if kind == "rayleigh" else norm.cdf(samp, mu, sd)
            axq.plot(qs, np.quantile(cdf, qs), lw=1.5, color=c, label=lbl)
        axq.plot([0, 1], [0, 1], "k--", lw=0.8)
        axq.set_title(f"{ttl} PIT Q-Q", fontsize=9); axq.grid(alpha=0.25)
        if col == 0:
            axq.legend(fontsize=7, frameon=False)
    fig.suptitle("Arm C (Complete Learned Posterior) — Recorded vs. AE-Reconstructed Distributions", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "distribution_overlays_and_qq.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Summary bar chart
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    labels = ["P3 rec", "P3 ae", "ArmC rec", "ArmC ae"]
    ks = ["P3_rec", "P3_ae", "ArmC_rec", "ArmC_ae"]
    for ax, mk, ttl in ((axes[0], "stk_spd_cm", "STICK Velocity (cm/s)"),
                        (axes[1], "pen_rate", "Ground Penetration Rate"),
                        (axes[2], "entropy", "Posterior Entropy")):
        ax.bar(range(4), [agg_store[k][mk] for k in ks], color=["#4c78a8", "#9ecae9", "#f58518", "#ffbb78"])
        ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8); ax.set_title(ttl); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "p3_vs_armc_summary.png", dpi=150)
    plt.close(fig)
    print("\n=== FINAL ARM C POSTERIOR VALIDATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
