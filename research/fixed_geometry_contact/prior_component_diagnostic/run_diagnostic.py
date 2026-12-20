"""Complete diagnostic isolating initial-state (pi) vs. transition (M) prediction errors
in the PhysMARD standalone contact prior.

NO model training for new architectures; Stage I checkpoints on /disk3 are NEVER modified.
Teacher posterior (g, gamma, xi) is strictly FROZEN across before/after Stage II distillation.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score, brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import clip
from models.foot_contact.chain import exact_edge_marginals
from models.foot_contact.geometry import FPS, FootState
from models.foot_contact.semantics import STICK, SLIDE, FREE, classify_contact_transitions
from utils.motion_process import recover_from_ric
from research.fixed_geometry_contact.models_abc import ContactModelABC, load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import (
    DATA_ROOT, CKPT_DIR, SEEDS, LEFT_ANKLE, LEFT_TOE, RIGHT_ANKLE, RIGHT_TOE,
    compute_feature_stats, load_split_dataset, make_batch,
)
from research.fixed_geometry_contact.eval_complete import build_synthetic_7state_fixture, UP_CACHE
from research.fixed_geometry_contact.distill_stage2 import distill_one
from research.fixed_geometry_contact.prior_component_diagnostic.oracle_utils import (
    build_oracle_markov,
    decompose_kl_loss,
    forward_markov_marginals,
    sample_markov_crn,
)

DIAG_DIR = ROOT / "research" / "fixed_geometry_contact" / "prior_component_diagnostic"
RES_DIR = DIAG_DIR / "results"
FIG_DIR = DIAG_DIR / "figures"

STATE_NAMES = [s.name for s in FootState]
REGIME_NAMES = {STICK: "STICK", SLIDE: "SLIDE", FREE: "FREE"}
N_MC = 32
ARMS = ("LL", "OL", "LO", "OO")


def paired_bootstrap_ci(vals_a, vals_b, n_boot=1000, seed=42):
    """Paired bootstrap 95% CI on mean(vals_a - vals_b) across source motions."""
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci95_lo": float(np.quantile(means, 0.025)),
        "ci95_hi": float(np.quantile(means, 0.975)),
    }


def compute_teacher_cache(model, ds, device):
    """Compute and freeze teacher (g, f_ll, e_ll, gamma, xi) once per Stage I checkpoint."""
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(ds["lens"]), 32):
            idxs = list(range(start, min(start + 32, len(ds["lens"]))))
            ank, toe, lens, sides, text = make_batch(ds, idxs, device)
            B, T = ank.shape[:2]
            if model.mode == "C_det_smpl_mean":
                g = model.smpl_mean[sides]
            else:
                g, _ = model.geometry_encoder(ank, toe, lens, sides)
            f_ll, e_ll = model.compatibility(ank, toe, g, lens)
            t_init, t_edge = model.contact_prior(text, g, sides, T)
            gamma, xi = exact_edge_marginals(t_init, f_ll, t_edge + e_ll, lens)
            chunks.append({
                "idxs": idxs,
                "lens": lens,
                "sides": sides,
                "text": text,
                "g": g,
                "f_ll": f_ll,
                "e_ll": e_ll,
                "gamma": gamma,
                "xi": xi,
                "caps": [ds["caps"][i] for i in idxs],
            })
    return chunks


def compute_pooled_reference(train_chunks):
    """Training-pooled unconditional (pi_bar, M_bar) from frozen teacher posteriors."""
    pi_cnt = torch.zeros(7, dtype=torch.float64)
    m_cnt = torch.zeros(7, 7, dtype=torch.float64)
    for ch in train_chunks:
        g = ch["gamma"].detach().cpu().double()
        x = ch["xi"].detach().cpu().double()
        lens = ch["lens"].cpu()
        T_m1 = x.shape[1]
        valid_e = torch.arange(T_m1)[None] < (lens[:, None] - 1)
        pi_cnt += g[:, 0].sum(dim=0)
        m_cnt += (x * valid_e.unsqueeze(-1).unsqueeze(-1)).sum(dim=(0, 1))
    pi_bar = (pi_cnt / pi_cnt.sum().clamp_min(1e-30)).clamp_min(1e-12)
    m_bar = (m_cnt / m_cnt.sum(dim=-1, keepdim=True).clamp_min(1e-30)).clamp_min(1e-12)
    return torch.log(pi_bar).float(), torch.log(m_bar).float()


def evaluate_stage(model, val_chunks, pooled_init_lp, pooled_edge_lp, device,
                   compute_four_arm=True, collect_matrices=False, seed=0):
    """Evaluate KL decomposition (correct/deranged/pooled), 4-arm oracle substitution, and temporal curves."""
    model.eval()
    tmat = classify_contact_transitions(
        torch.arange(7, device=device)[:, None], torch.arange(7, device=device)[None, :]
    )

    # Accumulators for KL decomposition
    decomp_by_cond = {c: [] for c in ("correct", "deranged", "pooled")}
    # Per-sequence metrics for 4 arms (source-motion level aggregation later)
    arm_seq = {a: {"node_tv": [], "edge_tv": [], "gr_err": [], "sw_err": [], "sw_cov90": [], "gr_cov90": [],
                   "dur_err": [], "onset_err": [], "release_err": [], "gr_frac": [], "sw_freq": [],
                   "bilat_alt": [], "bilat_sync": []} for a in ARMS}
    # Temporal curves: max length 196, plus 20 normalized bins
    max_t = 196
    n_bins = 20
    temp_abs_sum = {a: np.zeros(max_t, dtype=np.float64) for a in ARMS}
    temp_abs_cnt = np.zeros(max_t, dtype=np.float64)
    temp_norm_sum = {a: np.zeros(n_bins, dtype=np.float64) for a in ARMS}
    temp_norm_cnt = np.zeros(n_bins, dtype=np.float64)
    ll_minus_ol_sum = np.zeros(max_t, dtype=np.float64)

    # Transition matrices & KL breakdown (only when requested, e.g. Config C)
    agg_xi = np.zeros((7, 7), dtype=np.float64)
    agg_l_edge = np.zeros((7, 7), dtype=np.float64)
    agg_kl_mat = np.zeros((7, 7), dtype=np.float64)
    phase_xi = {p: np.zeros((7, 7), dtype=np.float64) for p in ("early", "mid", "late")}
    phase_l_edge = {p: np.zeros((7, 7), dtype=np.float64) for p in ("early", "mid", "late")}
    action_kw = ("walk", "run", "jump", "stand")
    act_xi = {k: np.zeros((7, 7), dtype=np.float64) for k in action_kw}
    act_l_edge = {k: np.zeros((7, 7), dtype=np.float64) for k in action_kw}
    fallback_stats = {eps: {"valid": 0, "fb": 0} for eps in (1e-6, 1e-9, 1e-12, 1e-15)}
    oo_node_max_err = 0.0
    oo_edge_max_err = 0.0

    with torch.no_grad():
        for ch_i, ch in enumerate(val_chunks):
            lens = ch["lens"]
            sides = ch["sides"]
            text = ch["text"]
            g = ch["g"]
            gamma = ch["gamma"]
            xi = ch["xi"]
            caps = ch["caps"]
            B, T = gamma.shape[:2]

            # 1) Correct, deranged (roll by 2 guarantees 100% changed source motions), pooled
            text_der = text.roll(2, dims=0)
            ilp_c, elp_c = model.contact_prior(text, g, sides, T)
            ilp_d, elp_d = model.contact_prior(text_der, g, sides, T)
            ilp_p = pooled_init_lp.to(device).unsqueeze(0).expand(B, 7)
            elp_p = pooled_edge_lp.to(device).unsqueeze(0).unsqueeze(0).expand(B, T - 1, 7, 7)

            for cname, ilp, elp in (("correct", ilp_c, elp_c), ("deranged", ilp_d, elp_d), ("pooled", ilp_p, elp_p)):
                ps, _ = decompose_kl_loss(gamma, xi, ilp, elp, lens)
                decomp_by_cond[cname].append(ps)

            # Fallback threshold sensitivity
            for eps in fallback_stats:
                _, _, fst = build_oracle_markov(gamma, xi, ilp_c, elp_c, lens, eps=eps)
                fallback_stats[eps]["valid"] += fst["n_valid_rows"]
                fallback_stats[eps]["fb"] += fst["n_fallback_rows"]

            if collect_matrices:
                valid_e = (torch.arange(T - 1, device=device)[None] < (lens[:, None] - 1)).double()
                gd = gamma.double()
                xd = xi.double()
                mp_d = torch.exp(elp_c.double())
                # Occupancy-weighted learned expected joint: gamma_{t-1}(i) * M_learned(j|i)
                l_joint = gd[:, :-1, :, None] * mp_d
                m_star = xd / gd[:, :-1, :, None].clamp_min(1e-30)
                kl_ij = xd * (torch.log(m_star.clamp_min(1e-30)) - elp_c.double())
                w_mask = valid_e.unsqueeze(-1).unsqueeze(-1)
                agg_xi += (xd * w_mask).sum(dim=(0, 1)).cpu().numpy()
                agg_l_edge += (l_joint * w_mask).sum(dim=(0, 1)).cpu().numpy()
                agg_kl_mat += (kl_ij * w_mask).sum(dim=(0, 1)).cpu().numpy()

                for bi in range(B):
                    L = int(lens[bi].item())
                    if L < 2:
                        continue
                    t1 = max(1, (L - 1) // 3)
                    t2 = max(t1 + 1, 2 * (L - 1) // 3)
                    for pn, sl in (("early", slice(0, t1)), ("mid", slice(t1, t2)), ("late", slice(t2, L - 1))):
                        phase_xi[pn] += xd[bi, sl].sum(dim=0).cpu().numpy()
                        phase_l_edge[pn] += l_joint[bi, sl].sum(dim=0).cpu().numpy()
                    cap_l = caps[bi].lower()
                    for kw in action_kw:
                        if kw in cap_l:
                            act_xi[kw] += xd[bi, :L - 1].sum(dim=0).cpu().numpy()
                            act_l_edge[kw] += l_joint[bi, :L - 1].sum(dim=0).cpu().numpy()

            if not compute_four_arm:
                continue

            # 2) Four-arm oracle substitution
            o_init, o_edge, _ = build_oracle_markov(gamma, xi, ilp_c, elp_c, lens, eps=1e-12)
            arm_params = {
                "LL": (ilp_c, elp_c),
                "OL": (o_init, elp_c),
                "LO": (ilp_c, o_edge),
                "OO": (o_init, o_edge),
            }
            # CRN uniforms shared across all 4 arms
            gen = torch.Generator(device=device).manual_seed(10000 + seed * 100 + ch_i)
            uniforms = torch.rand(B, N_MC, T, generator=gen, device=device, dtype=torch.float64).clamp(1e-7, 1 - 1e-7)

            post_map = gamma.argmax(dim=-1)  # [B, T]
            arm_nodes = {}
            arm_paths = {}
            for arm in ARMS:
                ai, ae = arm_params[arm]
                nodes, edges = forward_markov_marginals(ai, ae, lens)
                arm_nodes[arm] = nodes
                if arm == "OO":
                    vt = torch.arange(T, device=device)[None] < lens[:, None]
                    ve = torch.arange(T - 1, device=device)[None] < (lens[:, None] - 1)
                    oo_node_max_err = max(oo_node_max_err, float((nodes[vt] - gamma[vt]).abs().max().item()))
                    oo_edge_max_err = max(oo_edge_max_err, float((edges[ve] - xi[ve]).abs().max().item()))

                node_tv = 0.5 * (nodes - gamma).abs().sum(dim=-1)  # [B, T]
                edge_tv = 0.5 * (edges - xi).abs().sum(dim=(-1, -2))  # [B, T-1]
                paths = sample_markov_crn(ai, ae, uniforms)  # [B, S, T]
                arm_paths[arm] = paths

                for bi in range(B):
                    L = int(lens[bi].item())
                    ntv = node_tv[bi, :L].cpu().numpy()
                    etv = edge_tv[bi, :L - 1].cpu().numpy()
                    arm_seq[arm]["node_tv"].append(float(ntv.mean()))
                    arm_seq[arm]["edge_tv"].append(float(etv.mean()))

                    # Temporal curves
                    temp_abs_sum[arm][:L] += ntv
                    if arm == "LL":
                        temp_abs_cnt[:L] += 1.0
                    pos = np.linspace(0, n_bins - 1e-6, L).astype(int)
                    for p_i, val in zip(pos, ntv):
                        temp_norm_sum[arm][p_i] += val
                        if arm == "LL":
                            temp_norm_cnt[p_i] += 1.0

                    # Sampled sequence metrics (per foot)
                    p_seq = post_map[bi, :L]
                    p_gr = float((p_seq > 0).float().mean().item())
                    p_sw = float((p_seq[1:] != p_seq[:-1]).float().mean().item())
                    p_on = int(((p_seq[1:] > 0) & (p_seq[:-1] == 0)).sum().item())
                    p_rel = int(((p_seq[1:] == 0) & (p_seq[:-1] > 0)).sum().item())
                    p_dur = float(L / max(1 + int((p_seq[1:] != p_seq[:-1]).sum().item()), 1))

                    s_seq = paths[bi, :, :L]  # [S, L]
                    s_gr = (s_seq > 0).float().mean(dim=1).cpu().numpy()
                    s_sw = (s_seq[:, 1:] != s_seq[:, :-1]).float().mean(dim=1).cpu().numpy()
                    s_on = ((s_seq[:, 1:] > 0) & (s_seq[:, :-1] == 0)).sum(dim=1).float().cpu().numpy()
                    s_rel = ((s_seq[:, 1:] == 0) & (s_seq[:, :-1] > 0)).sum(dim=1).float().cpu().numpy()
                    s_dur = L / np.maximum(1.0 + (s_seq[:, 1:] != s_seq[:, :-1]).sum(dim=1).float().cpu().numpy(), 1.0)

                    lo_s, hi_s = np.quantile(s_sw, [0.05, 0.95])
                    lo_g, hi_g = np.quantile(s_gr, [0.05, 0.95])
                    arm_seq[arm]["gr_frac"].append(float(np.mean(s_gr)))
                    arm_seq[arm]["sw_freq"].append(float(np.mean(s_sw)))
                    arm_seq[arm]["gr_err"].append(float(abs(np.mean(s_gr) - p_gr)))
                    arm_seq[arm]["sw_err"].append(float(abs(np.mean(s_sw) - p_sw)))
                    arm_seq[arm]["dur_err"].append(float(abs(np.mean(s_dur) - p_dur)))
                    arm_seq[arm]["onset_err"].append(float(abs(np.mean(s_on) - p_on)))
                    arm_seq[arm]["release_err"].append(float(abs(np.mean(s_rel) - p_rel)))
                    arm_seq[arm]["sw_cov90"].append(float(lo_s <= p_sw <= hi_s))
                    arm_seq[arm]["gr_cov90"].append(float(lo_g <= p_gr <= hi_g))

            # Initial-state perturbation persistence: ||gamma_t(LL) - gamma_t(OL)||_TV
            diff_ll_ol = 0.5 * (arm_nodes["LL"] - arm_nodes["OL"]).abs().sum(dim=-1)
            for bi in range(B):
                L = int(lens[bi].item())
                ll_minus_ol_sum[:L] += diff_ll_ol[bi, :L].cpu().numpy()

            # Bilateral metrics (conditionally independent L/R pairs at even/odd indices)
            for arm in ARMS:
                p_all = arm_paths[arm]
                for bi in range(0, B - 1, 2):
                    L = int(lens[bi].item())
                    lg = (p_all[bi, :, :L] > 0)
                    rg = (p_all[bi + 1, :, :L] > 0)
                    alt = (lg ^ rg).float().mean().item()
                    sync = (lg == rg).float().mean().item()
                    arm_seq[arm]["bilat_alt"].append(float(alt))
                    arm_seq[arm]["bilat_sync"].append(float(sync))

    # Aggregate KL decomposition
    decomp_summary = {}
    for cname in ("correct", "deranged", "pooled"):
        keys = decomp_by_cond[cname][0].keys()
        cat = {k: np.concatenate([d[k] for d in decomp_by_cond[cname]]) for k in keys}
        tot_kl_sum = float(np.sum(cat["kl_total"]))
        decomp_summary[cname] = {k: float(np.mean(v)) for k, v in cat.items()}
        decomp_summary[cname]["kl_pi_share_of_total"] = float(np.sum(cat["kl_pi"]) / max(tot_kl_sum, 1e-12))
        decomp_summary[cname]["kl_m_share_of_total"] = float(np.sum(cat["kl_m_seq"]) / max(tot_kl_sum, 1e-12))

    # Text conditioning advantages separately for pi and M
    def _adv(c_key, r_key):
        return {
            "kl_pi_adv": float(decomp_summary[r_key]["kl_pi"] - decomp_summary[c_key]["kl_pi"]),
            "ce_pi_adv": float(decomp_summary[r_key]["ce_pi"] - decomp_summary[c_key]["ce_pi"]),
            "kl_m_per_trans_adv": float(decomp_summary[r_key]["kl_m_per_trans"] - decomp_summary[c_key]["kl_m_per_trans"]),
            "ce_m_per_trans_adv": float(decomp_summary[r_key]["ce_m_per_trans"] - decomp_summary[c_key]["ce_m_per_trans"]),
            "kl_m_seq_adv": float(decomp_summary[r_key]["kl_m_seq"] - decomp_summary[c_key]["kl_m_seq"]),
        }
    text_adv = {
        "deranged_minus_correct": _adv("correct", "deranged"),
        "pooled_minus_correct": _adv("correct", "pooled"),
    }

    out = {
        "decomp": decomp_summary,
        "text_advantage": text_adv,
        "fallback_sensitivity": {
            str(e): {"n_valid": v["valid"], "n_fallback": v["fb"], "frac": v["fb"] / max(v["valid"], 1)}
            for e, v in fallback_stats.items()
        },
    }

    if compute_four_arm:
        arm_summary = {a: {k: float(np.mean(v)) for k, v in arm_seq[a].items()} for a in ARMS}
        # Source-motion-level paired bootstrap (average L/R feet within each source motion)
        def _src(arr):
            a = np.asarray(arr)
            return 0.5 * (a[0::2] + a[1::2])
        cis = {
            "OL_minus_LL_node_tv": paired_bootstrap_ci(_src(arm_seq["OL"]["node_tv"]), _src(arm_seq["LL"]["node_tv"])),
            "LO_minus_LL_node_tv": paired_bootstrap_ci(_src(arm_seq["LO"]["node_tv"]), _src(arm_seq["LL"]["node_tv"])),
            "OO_minus_LL_node_tv": paired_bootstrap_ci(_src(arm_seq["OO"]["node_tv"]), _src(arm_seq["LL"]["node_tv"])),
            "OL_minus_LL_sw_err": paired_bootstrap_ci(_src(arm_seq["OL"]["sw_err"]), _src(arm_seq["LL"]["sw_err"])),
            "LO_minus_LL_sw_err": paired_bootstrap_ci(_src(arm_seq["LO"]["sw_err"]), _src(arm_seq["LL"]["sw_err"])),
        }
        valid_t_mask = temp_abs_cnt >= 20
        ll_ol_curve = (ll_minus_ol_sum / np.maximum(temp_abs_cnt, 1.0))
        half_val = 0.5 * ll_ol_curve[0]
        half_life = int(np.argmax(ll_ol_curve < half_val)) if (ll_ol_curve < half_val).any() else -1
        out["four_arm"] = arm_summary
        out["paired_bootstrap_ci"] = cis
        out["oo_reconstruction_check"] = {"max_node_err": oo_node_max_err, "max_edge_err": oo_edge_max_err}
        out["init_perturbation_half_life_frames"] = half_life
        out["init_perturbation_half_life_sec"] = float(half_life / FPS) if half_life >= 0 else -1.0
        out["temporal_curves"] = {
            "abs_cnt": temp_abs_cnt[:120].tolist(),
            "abs": {a: (temp_abs_sum[a] / np.maximum(temp_abs_cnt, 1.0))[:120].tolist() for a in ARMS},
            "norm": {a: (temp_norm_sum[a] / np.maximum(temp_norm_cnt, 1.0)).tolist() for a in ARMS},
            "ll_minus_ol_tv": ll_ol_curve[:120].tolist(),
        }

    if collect_matrices:
        def _row_norm(m):
            return (m / np.maximum(m.sum(axis=1, keepdims=True), 1e-30)).tolist()
        tmat_np = tmat.cpu().numpy()
        regime_kl = {}
        for rc, rname in REGIME_NAMES.items():
            regime_kl[rname] = float(agg_kl_mat[tmat_np == rc].sum())
        diag_kl = float(np.trace(agg_kl_mat))
        a2g_kl = float(agg_kl_mat[0, 1:].sum())
        g2a_kl = float(agg_kl_mat[1:, 0].sum())
        g2g_kl = float(agg_kl_mat[1:, 1:].sum()) - float(np.trace(agg_kl_mat[1:, 1:]))
        tot_kl = float(agg_kl_mat.sum())
        out["transition_matrices"] = {
            "oracle_row_norm": _row_norm(agg_xi),
            "learned_row_norm": _row_norm(agg_l_edge),
            "diff_row_norm": (np.array(_row_norm(agg_xi)) - np.array(_row_norm(agg_l_edge))).tolist(),
            "kl_matrix": agg_kl_mat.tolist(),
            "kl_total": tot_kl,
            "kl_by_regime": regime_kl,
            "kl_breakdown": {
                "self_transition": diag_kl,
                "air_to_ground": a2g_kl,
                "ground_to_air": g2a_kl,
                "ground_to_ground_switch": g2g_kl,
            },
            "phases": {p: {"oracle": _row_norm(phase_xi[p]), "learned": _row_norm(phase_l_edge[p])}
                       for p in ("early", "mid", "late")},
            "actions": {k: {"oracle": _row_norm(act_xi[k]), "learned": _row_norm(act_l_edge[k]),
                            "mass": float(act_xi[k].sum())} for k in action_kw},
        }
    return out


def eval_independent_four_arm(model, smpl_mean, smpl_cov, clip_model, train_ids_set, device):
    """Independent physical validation of all 4 arms (LL, OL, LO, OO) on synthetic 7-state & UnderPressure."""
    model.eval()
    chol = torch.linalg.cholesky(smpl_cov[0] + 1e-6 * torch.eye(6))
    perturbed_g = smpl_mean[0] + (torch.randn(6, generator=torch.Generator().manual_seed(99)) @ chol.T)
    conditions = {
        "exact_smpl_mean": (smpl_mean[0], 0.0, 0.0),
        "perturbed_smpl_shape": (perturbed_g, 0.0, 0.0),
        "offset_plus_2cm": (smpl_mean[0], 0.02, 0.0),
        "kinematic_noise_5mm": (smpl_mean[0], 0.0, 0.005),
    }
    text_dummy = torch.zeros(1, 512, device=device)
    sides = torch.tensor([0], dtype=torch.long, device=device)
    syn_out = {}
    for cname, (gv, yoff, nsd) in conditions.items():
        ank, toe, gt = build_synthetic_7state_fixture(gv, device, y_offset=yoff, noise_sd=nsd, seed=7)
        lens = torch.tensor([len(gt)], dtype=torch.long, device=device)
        with torch.no_grad():
            g = model.smpl_mean[sides] if model.mode == "C_det_smpl_mean" else model.geometry_encoder(ank, toe, lens, sides)[0]
            f_ll, e_ll = model.compatibility(ank, toe, g, lens)
            ilp, elp = model.contact_prior(text_dummy, g, sides, len(gt))
            gamma, xi = exact_edge_marginals(ilp, f_ll, elp + e_ll, lens)
            oi, oe, _ = build_oracle_markov(gamma, xi, ilp, elp, lens)
            syn_out[cname] = {}
            for arm, (ai, ae) in (("LL", (ilp, elp)), ("OL", (oi, elp)), ("LO", (ilp, oe)), ("OO", (oi, oe))):
                nodes, _ = forward_markov_marginals(ai, ae, lens)
                pred = nodes[0].argmax(dim=-1).cpu().numpy()
                syn_out[cname][arm] = {
                    "macro_f1": float(f1_score(gt, pred, labels=list(range(7)), average="macro", zero_division=0)),
                    "acc": float((gt == pred).mean()),
                }

    # UnderPressure binary loading validation on 64 motions DISJOINT from the 512 training IDs
    up = np.load(UP_CACHE, allow_pickle=True)
    mids, lens_up, offs, rc = up["motion_ids"], up["lengths"], up["offsets"], up["regional_contacts_u8"]
    rng = np.random.default_rng(777)
    candidates = [i for i, m in enumerate(mids) if str(m) not in train_ids_set]
    rng.shuffle(candidates)
    y_true = []
    y_prob = {a: [] for a in ARMS}
    used = 0
    for idx in candidates:
        if used >= 64:
            break
        mid = str(mids[idx])
        vp = DATA_ROOT / "new_joint_vecs" / f"{mid}.npy"
        tp = DATA_ROOT / "texts" / f"{mid}.txt"
        if not vp.exists() or not tp.exists():
            continue
        arr = np.load(vp)[:, :67].astype(np.float32)
        L = min(len(arr), int(lens_up[idx]))
        if L < 16 or not np.isfinite(arr[:L]).all():
            continue
        w = recover_from_ric(torch.from_numpy(arr[:L]).unsqueeze(0), 22)[0].numpy()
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
        with torch.no_grad():
            t_emb = clip_model.encode_text(clip.tokenize([cap], truncate=True).to(device)).float()
            off = int(offs[idx])
            gt_load = (rc[off:off + L].max(axis=-1) > 0).astype(np.int32)
            for s_i, (ai_j, ti_j) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
                ank = torch.from_numpy(w[:, ai_j]).to(device).unsqueeze(0)
                toe = torch.from_numpy(w[:, ti_j]).to(device).unsqueeze(0)
                ln_t = torch.tensor([L], device=device, dtype=torch.long)
                sd_t = torch.tensor([s_i], device=device, dtype=torch.long)
                g = model.smpl_mean[sd_t] if model.mode == "C_det_smpl_mean" else model.geometry_encoder(ank, toe, ln_t, sd_t)[0]
                f_ll, e_ll = model.compatibility(ank, toe, g, ln_t)
                ilp, elp = model.contact_prior(t_emb, g, sd_t, L)
                gamma, xi = exact_edge_marginals(ilp, f_ll, elp + e_ll, ln_t)
                oi, oe, _ = build_oracle_markov(gamma, xi, ilp, elp, ln_t)
                y_true.append(gt_load[:, s_i])
                for arm, (pi_l, m_l) in (("LL", (ilp, elp)), ("OL", (oi, elp)), ("LO", (ilp, oe)), ("OO", (oi, oe))):
                    nodes, _ = forward_markov_marginals(pi_l, m_l, ln_t)
                    prob = (1.0 - nodes[0, :L, 0]).clamp(1e-6, 1.0 - 1e-6).cpu().numpy()
                    y_prob[arm].append(prob)
        used += 1

    yt = np.concatenate(y_true)
    up_out = {"n_motions_disjoint_from_512_train": used, "n_foot_frames": int(len(yt)), "arms": {}}
    for arm in ARMS:
        yp = np.concatenate(y_prob[arm])
        yhat = (yp >= 0.5).astype(np.int32)
        up_out["arms"][arm] = {
            "binary_f1": float(f1_score(yt, yhat, zero_division=0)),
            "brier": float(brier_score_loss(yt, yp)),
            "log_loss": float(log_loss(yt, yp, labels=[0, 1])),
        }
    return {"synthetic_7state": syn_out, "underpressure": up_out}


def generate_figures(c_res):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Temporal error propagation (Config C seed 3407, before distillation)
    tc = c_res["seed3407"]["before"]["temporal_curves"]
    colors = {"LL": "#d62728", "OL": "#ff7f0e", "LO": "#1f77b4", "OO": "#2ca02c"}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    xs = np.arange(len(tc["abs"]["LL"]))
    for arm in ARMS:
        axes[0].plot(xs, tc["abs"][arm], color=colors[arm], lw=1.7, label=arm)
    axes[0].set_title("Node Marginal TV vs. Frame Index"); axes[0].set_xlabel("Frame (20 fps)"); axes[0].set_ylabel("TV error")
    axes[0].legend(fontsize=8, frameon=False); axes[0].grid(alpha=0.25)

    xn = np.linspace(0, 1, len(tc["norm"]["LL"]))
    for arm in ARMS:
        axes[1].plot(xn, tc["norm"][arm], color=colors[arm], lw=1.7, label=arm)
    axes[1].set_title("Node Marginal TV vs. Normalized Position"); axes[1].set_xlabel("t / T")
    axes[1].grid(alpha=0.25)

    axes[2].plot(xs / FPS, tc["ll_minus_ol_tv"], color="#9467bd", lw=1.9)
    hl = c_res["seed3407"]["before"]["init_perturbation_half_life_sec"]
    axes[2].axvline(hl, color="k", ls="--", lw=1.0, label=f"half-life = {hl:.2f}s")
    axes[2].set_title("Initial-State Perturbation ||LL - OL||_TV"); axes[2].set_xlabel("Elapsed time (s)")
    axes[2].legend(fontsize=8, frameon=False); axes[2].grid(alpha=0.25)
    fig.suptitle("Config C (Seed 3407, Stage I) — Temporal Error Propagation", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "temporal_error_propagation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Transition matrix heatmaps (oracle, learned, diff)
    tm = c_res["seed3407"]["before"]["transition_matrices"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    short = ["AIR", "FL_SK", "FL_SL", "FF_SK", "FF_SL", "TT_SK", "TT_SL"]
    for ax, (title, mat, cmap, vlim) in zip(
        axes,
        [("Oracle M* (occ-weighted)", tm["oracle_row_norm"], "Blues", (0, 1)),
         ("Learned M (occ-weighted)", tm["learned_row_norm"], "Blues", (0, 1)),
         ("Difference (Oracle - Learned)", tm["diff_row_norm"], "RdBu_r", (-0.5, 0.5))],
    ):
        im = ax.imshow(np.array(mat), cmap=cmap, vmin=vlim[0], vmax=vlim[1])
        ax.set_title(title); ax.set_xticks(range(7)); ax.set_yticks(range(7))
        ax.set_xticklabels(short, rotation=45, fontsize=7); ax.set_yticklabels(short, fontsize=7)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Config C (Seed 3407, Stage I) — Occupancy-Weighted 7-State Transition Matrices", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "transition_heatmaps_C.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Four-arm oracle substitution bar chart (mean across 3 seeds, before & after)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    metrics = [("node_tv", "Framewise Node TV ↓"), ("sw_err", "Switch-Freq MAE ↓"), ("sw_cov90", "Switch-Freq 90% Cov (target=0.90)")]
    x = np.arange(4)
    w = 0.36
    for ax, (mk, title) in zip(axes, metrics):
        bef = [np.mean([c_res[f"seed{s}"]["before"]["four_arm"][a][mk] for s in SEEDS]) for a in ARMS]
        aft = [np.mean([c_res[f"seed{s}"]["after"]["four_arm"][a][mk] for s in SEEDS]) for a in ARMS]
        ax.bar(x - w / 2, bef, width=w, color="#4c78a8", label="Before Stage II")
        ax.bar(x + w / 2, aft, width=w, color="#f58518", label="After Stage II")
        if mk == "sw_cov90":
            ax.axhline(0.90, color="k", ls="--", lw=1.0, label="Nominal 90%")
        ax.set_xticks(x); ax.set_xticklabels(ARMS); ax.set_title(title); ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Config C — Four-Arm Oracle Substitution (Mean across 3 Seeds)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "oracle_substitution_C.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Text conditioning split: pi vs M per-trans advantage (correct vs deranged vs pooled)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for ax, stage in zip(axes, ("before", "after")):
        d_pi = np.mean([c_res[f"seed{s}"][stage]["text_advantage"]["deranged_minus_correct"]["kl_pi_adv"] for s in SEEDS])
        p_pi = np.mean([c_res[f"seed{s}"][stage]["text_advantage"]["pooled_minus_correct"]["kl_pi_adv"] for s in SEEDS])
        d_m = np.mean([c_res[f"seed{s}"][stage]["text_advantage"]["deranged_minus_correct"]["kl_m_per_trans_adv"] for s in SEEDS])
        p_m = np.mean([c_res[f"seed{s}"][stage]["text_advantage"]["pooled_minus_correct"]["kl_m_per_trans_adv"] for s in SEEDS])
        xx = np.arange(2)
        ax.bar(xx - 0.18, [d_pi, d_m], width=0.35, label="Deranged - Correct")
        ax.bar(xx + 0.18, [p_pi, p_m], width=0.35, label="Pooled - Correct")
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xticks(xx); ax.set_xticklabels(["Initial π (per seq)", "Transition M (per trans)"])
        ax.set_ylabel("KL advantage (nats)"); ax.set_title(f"Config C — {stage.title()} Stage II")
        ax.legend(fontsize=7.5, frameon=False); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "text_conditioning_split.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()
    train_ds = load_split_dataset("train.txt", 512, clip_model, device)
    val_ds = load_split_dataset("val.txt", 128, clip_model, device)
    feat_mean, feat_sd = compute_feature_stats(train_ds)
    smpl_mean, smpl_cov, _, _ = load_smpl_buffers()
    # Recover train IDs for disjoint UnderPressure selection
    train_ids_all = [l.strip() for l in (DATA_ROOT / "train.txt").read_text().splitlines() if l.strip()]
    rng_tr = np.random.default_rng(12345)
    rng_tr.shuffle(train_ids_all)
    train_ids_set = set(train_ids_all[:600])

    # ---- PRIORITY: Config C (all 3 seeds, before & after Stage II distillation, frozen teacher) ----
    c_results = {}
    indep_results = {"C_det_smpl_mean": {}}
    for seed in SEEDS:
        ck_path = CKPT_DIR / f"C_det_smpl_mean_seed{seed}.pt"
        model = ContactModelABC("C_det_smpl_mean", feat_mean, feat_sd, smpl_mean, smpl_cov).to(device)
        model.load_state_dict(torch.load(ck_path, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        model.eval()

        train_chunks = compute_teacher_cache(model, train_ds, device)
        val_chunks = compute_teacher_cache(model, val_ds, device)
        p_init, p_edge = compute_pooled_reference(train_chunks)

        before = evaluate_stage(model, val_chunks, p_init, p_edge, device,
                                compute_four_arm=True, collect_matrices=(seed == SEEDS[0]), seed=seed)
        indep_before = eval_independent_four_arm(model, smpl_mean, smpl_cov, clip_model, train_ids_set, device)

        # In-memory Stage II distillation (teacher posterior in val_chunks remains STRICTLY FROZEN!)
        l0, l1 = distill_one(model, train_ds, feat_mean, feat_sd, device, seed)
        after = evaluate_stage(model, val_chunks, p_init, p_edge, device,
                               compute_four_arm=True, collect_matrices=False, seed=seed)

        c_results[f"seed{seed}"] = {"distill_loss": [l0, l1], "before": before, "after": after}
        indep_results["C_det_smpl_mean"][f"seed{seed}"] = indep_before
        d_b = before["decomp"]["correct"]
        d_a = after["decomp"]["correct"]
        print(f"[C s={seed}] KL_pi={d_b['kl_pi']:.3f}->{d_a['kl_pi']:.3f} ({d_b['kl_pi_share_of_total']*100:.1f}% share) | "
              f"KL_M/t={d_b['kl_m_per_trans']:.3f}->{d_a['kl_m_per_trans']:.3f} | "
              f"TV: LL={before['four_arm']['LL']['node_tv']:.3f} OL={before['four_arm']['OL']['node_tv']:.3f} "
              f"LO={before['four_arm']['LO']['node_tv']:.3f} OO={before['four_arm']['OO']['node_tv']:.2e} | "
              f"hl={before['init_perturbation_half_life_sec']:.2f}s", flush=True)

    (RES_DIR / "C_diagnostic.json").write_text(json.dumps(c_results, indent=2) + "\n")
    generate_figures(c_results)

    # ---- CONTROLS: Configs A & B (all 3 seeds, before & after Stage II distillation, frozen teacher) ----
    ab_results = {}
    for mode in ("A_learned", "B_fixed_smpl_prior"):
        ab_results[mode] = {}
        indep_results[mode] = {}
        for seed in SEEDS:
            ck_path = CKPT_DIR / f"{mode}_seed{seed}.pt"
            model = ContactModelABC(mode, feat_mean, feat_sd, smpl_mean, smpl_cov).to(device)
            model.load_state_dict(torch.load(ck_path, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            model.eval()

            train_chunks = compute_teacher_cache(model, train_ds, device)
            val_chunks = compute_teacher_cache(model, val_ds, device)
            p_init, p_edge = compute_pooled_reference(train_chunks)

            before = evaluate_stage(model, val_chunks, p_init, p_edge, device,
                                    compute_four_arm=True, collect_matrices=False, seed=seed)
            if seed == SEEDS[0]:
                indep_results[mode][f"seed{seed}"] = eval_independent_four_arm(
                    model, smpl_mean, smpl_cov, clip_model, train_ids_set, device
                )
            l0, l1 = distill_one(model, train_ds, feat_mean, feat_sd, device, seed)
            after = evaluate_stage(model, val_chunks, p_init, p_edge, device,
                                   compute_four_arm=True, collect_matrices=False, seed=seed)
            ab_results[mode][f"seed{seed}"] = {"distill_loss": [l0, l1], "before": before, "after": after}
            d_b = before["decomp"]["correct"]
            d_a = after["decomp"]["correct"]
            print(f"[{mode[:1]} s={seed}] KL_pi={d_b['kl_pi']:.3f}->{d_a['kl_pi']:.3f} ({d_b['kl_pi_share_of_total']*100:.1f}% share) | "
                  f"KL_M/t={d_b['kl_m_per_trans']:.3f}->{d_a['kl_m_per_trans']:.3f} | "
                  f"TV: LL={before['four_arm']['LL']['node_tv']:.3f} OL={before['four_arm']['OL']['node_tv']:.3f} "
                  f"LO={before['four_arm']['LO']['node_tv']:.3f}", flush=True)

    (RES_DIR / "AB_controls.json").write_text(json.dumps(ab_results, indent=2) + "\n")
    (RES_DIR / "independent_validation.json").write_text(json.dumps(indep_results, indent=2) + "\n")
    print("\n=== PRIOR COMPONENT DIAGNOSTIC COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
