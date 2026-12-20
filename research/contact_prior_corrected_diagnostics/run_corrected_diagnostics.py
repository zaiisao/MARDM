"""Corrected frozen-checkpoint diagnostic suite for PhysMARD standalone contact models.

Zero retraining. Evaluates Arm C (primary), plus A & B controls, all seed 3407.
Corrects EB-01..EB-05, runs laterality localization, duration/hazard/oracle/Markov-projection
audits, temporal prompt trajectories, and exports compact offline NPZ artifacts.
"""

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import clip

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.foot_contact.geometry import FPS
from models.foot_contact.semantics import STICK, SLIDE, FREE, classify_contact_transitions
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.region_balanced_contact_training.chain_fast import marginals
from research.region_balanced_contact_training.eval_prior import prior_marginals, sample, safe_log
from research.full_dataset_contact_training.train_full import (
    STORE as DATA_STORE, make_entries, build_length_buckets, collate_batch,
)
from research.full_dataset_contact_training.eval_compare import BASE_STORE, load_config_a
from research.fixed_geometry_contact.prior_component_diagnostic.oracle_utils import (
    build_oracle_markov, forward_markov_marginals, sample_markov_crn,
)

B_STORE = Path("/disk3/jaehoon/full_dataset_contact_20261221")
C_STORE = Path("/disk3/jaehoon/full_dataset_frozen_20261221")
SERVER_ART = Path("/disk3/jaehoon/contact_prior_diag_20261221")
OUT_DIR = ROOT / "research" / "contact_prior_corrected_diagnostics"
FIG_DIR = OUT_DIR / "figures"
ART_DIR = OUT_DIR / "artifacts"

GROUP_7STATE = np.array([0, 1, 2, 3, 4, 5, 6])
GROUP_REGION = np.array([0, 1, 1, 2, 2, 2, 2])    # 0=air, 1=flat, 2=anterior
GROUP_PHYSICAL = np.array([0, 1, 2, 1, 2, 1, 2])  # 0=air, 1=stick, 2=slide
GROUP_BINARY = np.array([0, 1, 1, 1, 1, 1, 1])    # 0=air, 1=grounded

TMAT_NP = classify_contact_transitions(
    torch.arange(7)[:, None], torch.arange(7)[None, :]
).numpy()  # [7, 7]

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")


def classify_laterality_caption(cap: str):
    c = cap.lower()
    has_l = bool(re.search(r"\bleft\b", c))
    has_r = bool(re.search(r"\bright\b", c))
    has_leg_foot = bool(re.search(r"\b(leg|legs|foot|feet|knee|ankle|toe|toes|heel)\b", c))
    if not ((has_l ^ has_r) and has_leg_foot):
        return None, None
    side = "left" if has_l else "right"
    if re.search(r"\b(balanc|stand(s|ing)? on (his|her|their|one|the) (left|right))\b", c):
        cat = "single_leg_balance"
    elif re.search(r"\bkick(s|ed|ing)?\b", c):
        cat = "kick"
    elif re.search(r"\bhop(s|ped|ping)?\b", c):
        cat = "hop"
    elif re.search(r"\b(raise|raises|raising|lift|lifts|lifting)\b", c):
        cat = "raise_leg"
    elif re.search(r"\bstep(s|ped|ping)?\b", c):
        cat = "step"
    elif re.search(r"\bsupport\b", c):
        cat = "supporting_leg"
    else:
        cat = "ambiguous_other"
    return side, cat


def compute_episode_audit(paths_list, lengths_list, mapping=None, is_transition=False):
    """Episode stats separating episode-count-weighted vs frame-weighted & boundary censoring."""
    durs_all = []
    durs_unc = []
    dur_1, dur_2, dur_3 = 0, 0, 0
    frames_in_le3 = 0
    total_frames = 0
    sw_num, sw_den = 0, 0
    g2a, a2g = 0, 0
    # Hazard counts by duration d=1..10: surv[d] = #{D>=d}, exit[d] = #{D==d}
    surv = np.zeros(11, dtype=np.int64)
    exit_c = np.zeros(11, dtype=np.int64)

    for p_b, L in zip(paths_list, lengths_list):
        for row in p_b[:, :L]:
            if is_transition:
                if len(row) < 2:
                    continue
                seq = TMAT_NP[row[:-1], row[1:]]
            else:
                seq = mapping[row]
            n = len(seq)
            if n == 0:
                continue
            total_frames += n
            diffs = np.diff(seq) != 0
            sw_num += int(diffs.sum())
            sw_den += max(n - 1, 0)
            if not is_transition:
                g = row > 0
                g2a += int((g[:-1] & (~g[1:])).sum())
                a2g += int(((~g[:-1]) & g[1:]).sum())
            cuts = np.r_[0, np.where(diffs)[0] + 1, n]
            lens = np.diff(cuts)
            for ei, dl in enumerate(lens):
                durs_all.append(int(dl))
                censored = (ei == 0) or (ei == len(lens) - 1)
                if not censored:
                    durs_unc.append(int(dl))
                    for d in range(1, min(int(dl), 10) + 1):
                        surv[d] += 1
                    if dl <= 10:
                        exit_c[int(dl)] += 1
                if dl == 1:
                    dur_1 += 1
                elif dl == 2:
                    dur_2 += 1
                elif dl == 3:
                    dur_3 += 1
                if dl <= 3:
                    frames_in_le3 += int(dl)

    da = np.asarray(durs_all, dtype=np.float64)
    du = np.asarray(durs_unc, dtype=np.float64) if durs_unc else np.array([0.0])
    n_ep = max(len(da), 1)
    hazard = {str(d): float(exit_c[d] / surv[d]) if surv[d] > 0 else None for d in range(1, 11)}
    return {
        "n_episodes_all": int(len(da)),
        "n_episodes_uncensored": int(len(durs_unc)),
        "mean_frames_all": float(da.mean()),
        "median_frames_all": float(np.median(da)),
        "q10_q90_frames_all": [float(np.quantile(da, 0.1)), float(np.quantile(da, 0.9))],
        "median_frames_uncensored": float(np.median(du)),
        "mean_frames_uncensored": float(du.mean()),
        "ep_frac_1f": float(dur_1 / n_ep),
        "ep_frac_2f": float(dur_2 / n_ep),
        "ep_frac_3f": float(dur_3 / n_ep),
        "ep_frac_le3f": float((dur_1 + dur_2 + dur_3) / n_ep),
        "frame_frac_le3f": float(frames_in_le3 / max(total_frames, 1)),
        "switch_rate": float(sw_num / max(sw_den, 1)),
        "g2a_per_100f": float(100.0 * g2a / max(total_frames, 1)),
        "a2g_per_100f": float(100.0 * a2g / max(total_frames, 1)),
        "exit_hazard_d1_10": hazard,
    }


def load_caption_strings_for_split(split_file: str):
    """Map mid -> list of caption strings in the exact same order parse_captions produced."""
    out = {}
    for mid in (DATA_ROOT / split_file).read_text().splitlines():
        mid = mid.strip()
        if not mid:
            continue
        tp = DATA_ROOT / "texts" / f"{mid}.txt"
        if not tp.exists():
            continue
        caps = []
        for raw in tp.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            parts = line.split("#")
            cap = parts[0].strip()
            if cap:
                caps.append(cap)
        out[mid] = caps
    return out


def audit_derangement_contamination(val_data, val_entries, val_batches):
    """Measure exact contamination rate in previous roll(2, dims=0) batching."""
    n_tot = 0
    same_src = 0
    same_cap = 0
    motions = val_data["motions"]
    for bidx in val_batches:
        B = len(bidx)
        for i in range(B):
            j = (i - 2) % B
            ei, ej = val_entries[bidx[i]], val_entries[bidx[j]]
            mi, mj = motions[ei[0]], motions[ej[0]]
            n_tot += 1
            if mi["src"] == mj["src"]:
                same_src += 1
            if ei[2] == ej[2]:
                same_cap += 1
    return {
        "n_pairs": n_tot,
        "same_canonical_source_count": same_src,
        "same_canonical_source_frac": float(same_src / max(n_tot, 1)),
        "same_caption_id_count": same_cap,
        "same_caption_id_frac": float(same_cap / max(n_tot, 1)),
    }


def paired_bootstrap_src(src_dict_a, src_dict_b, n_boot=1000, seed=42):
    common = sorted(set(src_dict_a.keys()) & set(src_dict_b.keys()))
    diff = np.array([src_dict_a[k] - src_dict_b[k] for k in common], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    ms = diff[idx].mean(axis=1)
    return {"n_sources": len(common), "mean_diff": float(diff.mean()),
            "ci95_lo": float(np.quantile(ms, 0.025)), "ci95_hi": float(np.quantile(ms, 0.975))}


@torch.no_grad()
def eval_corrected_val_and_oracles(models_s1, models_s2, val_data, val_entries, val_batches, text_embs, device):
    """Corrected eval across A, B, C with explicit transition class, exact bilateral pairing,
    verified source-disjoint derangement, duration/hazard audit, and 4-arm oracle substitution."""
    motions = val_data["motions"]
    # Verify exact L/R pairing (even/odd entries generated together in make_entries!)
    for k in range(0, len(val_entries), 2):
        eL, eR = val_entries[k], val_entries[k + 1]
        assert eL[0] == eR[0] and eL[1] == 0 and eR[1] == 1 and eL[2] == eR[2] and eL[3] == eR[3] and eL[4] == eR[4]

    # Build verified source-disjoint derangement map for every val entry
    der_cid = {}
    all_srcs = [motions[e[0]]["src"] for e in val_entries]
    for i, e in enumerate(val_entries):
        j = (i + 37) % len(val_entries)
        while all_srcs[j] == all_srcs[i] or val_entries[j][2] == e[2]:
            j = (j + 1) % len(val_entries)
        der_cid[i] = val_entries[j][2]

    # Pair-level loader (processes matched L/R feet together so bilateral pairing is exact!)
    pair_ids = list(range(0, len(val_entries), 2))
    out_summary = {}
    dur_audit = {}
    oracle_out = {}
    save_subset = {}

    for mname in ("A_512", "B_full_learned", "C_full_frozen"):
        ms1, ms2 = models_s1[mname], models_s2[mname]
        # Accumulators
        exact_occ = np.zeros(3, dtype=np.float64)
        exact_post_occ = np.zeros(3, dtype=np.float64)
        src_adv = defaultdict(list)
        src_tv = defaultdict(list)
        all_pr_paths, all_po_paths, all_lens = [], [], []
        bilat_alt_pr, bilat_sync_pr, bilat_alt_po, bilat_sync_po = [], [], [], []
        arm_paths = {a: [] for a in ("LL", "OL", "LO", "OO")}
        arm_tv = {a: [] for a in ("LL", "OL", "LO", "OO")}
        arm_occ = {a: np.zeros(3, dtype=np.float64) for a in ("LL", "OL", "LO", "OO")}
        fb_valid, fb_cnt = 0, 0
        oo_max_node_err = 0.0
        n_mc = 8

        # Process 32 matched L/R motion pairs (=64 foot seqs) per batch
        for p_start in range(0, len(pair_ids), 32):
            p_slice = pair_ids[p_start:p_start + 32]
            idxs = []
            for pid in p_slice:
                idxs.extend([pid, pid + 1])
            ank, toe, lens, sides, txt = collate_batch(motions, text_embs, val_entries, idxs, device)
            der_cids = torch.tensor([der_cid[i] for i in idxs], dtype=torch.long)
            txt_d = text_embs[der_cids].to(device=device, dtype=torch.float32)
            B, T = ank.shape[:2]
            g = ms1.smpl_mean[sides]

            f_t, e_t = ms1.compatibility(ank, toe, g, lens)
            ti, te = ms1.contact_prior(txt, g, sides, T)
            gamma, xi = marginals(ti, f_t, te + e_t, lens)
            si, se = ms2.contact_prior(txt, g, sides, T)
            di, de = ms2.contact_prior(txt_d, g, sides, T)

            pm = prior_marginals(si.double().cpu().numpy(), se.double().cpu().numpy())
            # Exact expected pairwise prior marginals: p_edge[b,t,i,j] = pm[b,t,i] * M[b,t,i,j]
            pe = pm[:, :-1, :, None] * np.exp(se.double().cpu().numpy())
            gd = gamma.double().cpu().numpy()
            xd = xi.double().cpu().numpy()
            ln_np = lens.cpu().numpy()
            ve = np.arange(T - 1)[None] < (ln_np[:, None] - 1)
            vt = np.arange(T)[None] < ln_np[:, None]

            for tc_id in (STICK, SLIDE, FREE):
                cm = (TMAT_NP == tc_id)
                exact_occ[tc_id] += float((pe * cm[None, None] * ve[:, :, None, None]).sum())
                exact_post_occ[tc_id] += float((xd * cm[None, None] * ve[:, :, None, None]).sum())

            # Source-disjoint text advantage & node TV
            si_np, se_np = si.double().cpu().numpy(), se.double().cpu().numpy()
            di_np, de_np = di.double().cpu().numpy(), de.double().cpu().numpy()
            ce_c = -(gd[:, 0] * si_np).sum(-1) - ((xd * se_np).sum((-1, -2)) * ve).sum(-1)
            ce_d = -(gd[:, 0] * di_np).sum(-1) - ((xd * de_np).sum((-1, -2)) * ve).sum(-1)
            ntv = (0.5 * np.abs(pm - gd).sum(-1) * vt).sum(-1) / np.maximum(ln_np, 1)
            for bi, ei in enumerate(idxs):
                src = motions[val_entries[ei][0]]["src"]
                src_adv[src].append(float(ce_d[bi] - ce_c[bi]))
                src_tv[src].append(float(ntv[bi]))

            # Sampled paths & 4-arm oracle (only on first 6 chunks = 384 foot seqs for speed, deterministic!)
            if p_start < 192:
                gen = torch.Generator(device=device).manual_seed(7000 + p_start)
                u = torch.rand(B, n_mc, T, generator=gen, device=device, dtype=torch.float64).clamp(1e-7, 1 - 1e-7)
                oi, oe, fst = build_oracle_markov(gamma, xi, si, se, lens, eps=1e-12)
                fb_valid += fst["n_valid_rows"]; fb_cnt += fst["n_fallback_rows"]
                for arm, (ai, ae) in (("LL", (si, se)), ("OL", (oi, se)), ("LO", (si, oe)), ("OO", (oi, oe))):
                    nodes, edges = forward_markov_marginals(ai, ae, lens)
                    if arm == "OO":
                        oo_max_node_err = max(oo_max_node_err, float((nodes[torch.from_numpy(vt).to(device)] - gamma[torch.from_numpy(vt).to(device)]).abs().max().item()))
                    atv = 0.5 * (nodes - gamma).abs().sum(-1)
                    enp = edges.double().cpu().numpy()
                    for tc_id in (STICK, SLIDE, FREE):
                        arm_occ[arm][tc_id] += float((enp * (TMAT_NP == tc_id)[None, None] * ve[:, :, None, None]).sum())
                    ps = sample_markov_crn(ai, ae, u).cpu().numpy()
                    for bi in range(B):
                        L = int(ln_np[bi])
                        arm_tv[arm].append(float(atv[bi, :L].mean().item()))
                        arm_paths[arm].append(ps[bi, :, :L])
                        if arm == "LL":
                            all_pr_paths.append(ps[bi, :, :L])
                            all_lens.append(L)
                        elif arm == "OO":
                            all_po_paths.append(ps[bi, :, :L])
                    if arm in ("LL", "OO"):
                        for bi in range(0, B, 2):
                            L = int(ln_np[bi])
                            lg, rg = (ps[bi, :, :L] > 0), (ps[bi + 1, :, :L] > 0)
                            if arm == "LL":
                                bilat_alt_pr.append(float((lg ^ rg).mean()))
                                bilat_sync_pr.append(float((lg == rg).mean()))
                            else:
                                bilat_alt_po.append(float((lg ^ rg).mean()))
                                bilat_sync_po.append(float((lg == rg).mean()))

                # Export small representative offline subset for Arm C (first chunk = 64 feet)
                if mname == "C_full_frozen" and p_start == 0:
                    save_subset = {
                        "motion_ids": np.array([motions[val_entries[i][0]]["mid"] for i in idxs]),
                        "sources": np.array([motions[val_entries[i][0]]["src"] for i in idxs]),
                        "mirrored": np.array([motions[val_entries[i][0]]["mirrored"] for i in idxs]),
                        "sides": np.array([val_entries[i][1] for i in idxs]),
                        "lengths": ln_np,
                        "prior_init": np.exp(si_np).astype(np.float32),
                        "prior_edge": np.exp(se_np).astype(np.float32),
                        "post_gamma": gd.astype(np.float32),
                        "post_xi": xd.astype(np.float32),
                        "prior_paths": np.stack([p for p in arm_paths["LL"][:B]], axis=0).astype(np.int8) if False else None,
                    }
                    # Padded paths [B, n_mc, T]
                    save_subset["prior_paths"] = sample_markov_crn(si, se, u).cpu().numpy().astype(np.int8)
                    save_subset["post_paths"] = sample_markov_crn(oi, oe, u).cpu().numpy().astype(np.int8)

        exact_occ_n = exact_occ / max(exact_occ.sum(), 1e-12)
        exact_post_n = exact_post_occ / max(exact_post_occ.sum(), 1e-12)
        src_adv_mean = {k: float(np.mean(v)) for k, v in src_adv.items()}
        src_tv_mean = {k: float(np.mean(v)) for k, v in src_tv.items()}
        out_summary[mname] = {
            "verified_deranged_text_adv_per_seq": float(np.mean(list(src_adv_mean.values()))),
            "node_marginal_tv": float(np.mean(list(src_tv_mean.values()))),
            "exact_prior_transition_occ": {"STICK": float(exact_occ_n[STICK]), "SLIDE": float(exact_occ_n[SLIDE]), "FREE": float(exact_occ_n[FREE])},
            "exact_posterior_transition_occ": {"STICK": float(exact_post_n[STICK]), "SLIDE": float(exact_post_n[SLIDE]), "FREE": float(exact_post_n[FREE])},
            "bilateral_exact_paired": {
                "prior_alt": float(np.mean(bilat_alt_pr)), "prior_sync": float(np.mean(bilat_sync_pr)),
                "post_alt": float(np.mean(bilat_alt_po)), "post_sync": float(np.mean(bilat_sync_po)),
            },
            "_src_adv": src_adv_mean,
            "_src_tv": src_tv_mean,
        }
        dur_audit[mname] = {
            "prior_LL": {
                "7state": compute_episode_audit(all_pr_paths, all_lens, GROUP_7STATE),
                "region_3": compute_episode_audit(all_pr_paths, all_lens, GROUP_REGION),
                "physical_3": compute_episode_audit(all_pr_paths, all_lens, GROUP_PHYSICAL),
                "binary": compute_episode_audit(all_pr_paths, all_lens, GROUP_BINARY),
                "transition_3": compute_episode_audit(all_pr_paths, all_lens, is_transition=True),
            },
            "posterior_OO": {
                "7state": compute_episode_audit(all_po_paths, all_lens, GROUP_7STATE),
                "region_3": compute_episode_audit(all_po_paths, all_lens, GROUP_REGION),
                "physical_3": compute_episode_audit(all_po_paths, all_lens, GROUP_PHYSICAL),
                "binary": compute_episode_audit(all_po_paths, all_lens, GROUP_BINARY),
                "transition_3": compute_episode_audit(all_po_paths, all_lens, is_transition=True),
            },
        }
        oracle_out[mname] = {
            "oo_max_node_err": oo_max_node_err,
            "fallback_row_frac": float(fb_cnt / max(fb_valid, 1)),
            "arms": {
                a: {
                    "node_tv": float(np.mean(arm_tv[a])),
                    "occ": {nm: float(arm_occ[a][cid] / max(arm_occ[a].sum(), 1e-12))
                            for cid, nm in ((STICK, "STICK"), (SLIDE, "SLIDE"), (FREE, "FREE"))},
                    "binary_ep_le3f": compute_episode_audit(arm_paths[a], all_lens, GROUP_BINARY)["ep_frac_le3f"],
                    "physical_ep_le3f": compute_episode_audit(arm_paths[a], all_lens, GROUP_PHYSICAL)["ep_frac_le3f"],
                    "region_ep_le3f": compute_episode_audit(arm_paths[a], all_lens, GROUP_REGION)["ep_frac_le3f"],
                } for a in ("LL", "OL", "LO", "OO")
            },
        }
        print(f"[Corr {mname:14s}] adv={out_summary[mname]['verified_deranged_text_adv_per_seq']:+6.2f} "
              f"tv={out_summary[mname]['node_marginal_tv']:.3f} | "
              f"ex_pr_occ={ {k:round(v,3) for k,v in out_summary[mname]['exact_prior_transition_occ'].items()} } | "
              f"pr_bin<=3={dur_audit[mname]['prior_LL']['binary']['ep_frac_le3f']*100:.1f}% "
              f"po_bin<=3={dur_audit[mname]['posterior_OO']['binary']['ep_frac_le3f']*100:.1f}% | "
              f"pr_phys<=3={dur_audit[mname]['prior_LL']['physical_3']['ep_frac_le3f']*100:.1f}% "
              f"pr_reg<=3={dur_audit[mname]['prior_LL']['region_3']['ep_frac_le3f']*100:.1f}%", flush=True)

    # Paired bootstrap CIs (C vs A, C vs B)
    boot = {
        "C_minus_A_text_adv": paired_bootstrap_src(out_summary["C_full_frozen"]["_src_adv"], out_summary["A_512"]["_src_adv"]),
        "C_minus_B_text_adv": paired_bootstrap_src(out_summary["C_full_frozen"]["_src_adv"], out_summary["B_full_learned"]["_src_adv"]),
        "C_minus_A_tv": paired_bootstrap_src(out_summary["C_full_frozen"]["_src_tv"], out_summary["A_512"]["_src_tv"]),
        "C_minus_B_tv": paired_bootstrap_src(out_summary["C_full_frozen"]["_src_tv"], out_summary["B_full_learned"]["_src_tv"]),
    }
    for m in out_summary.values():
        m.pop("_src_adv", None); m.pop("_src_tv", None)
    out_summary["paired_bootstrap_src"] = boot
    return out_summary, dur_audit, oracle_out, save_subset


@torch.no_grad()
def run_markov_projection_audit(model_s1, val_data, val_entries, text_embs, device):
    """Test how much fragmentation arises purely from projecting heterogeneous posterior paths
    of equivalent action descriptions into a single first-order Markov chain."""
    cap_map = load_caption_strings_for_split("val.txt")
    motions = val_data["motions"]
    groups = defaultdict(list)
    for k in range(0, len(val_entries), 2):
        ei = val_entries[k]
        mid = motions[ei[0]]["mid"]
        cap = cap_map.get(mid, [""])[0].lower()
        for kw in ("walk", "stand", "run", "jump"):
            if re.search(rf"\b{kw}\w*\b", cap):
                groups[kw].append(k)
                break

    res = {}
    T_fix = 80
    for kw, pids in groups.items():
        if len(pids) < 12:
            continue
        sel = pids[:40]
        # Take left foot (even entry) of motions with length >= T_fix
        sel = [p for p in sel if val_entries[p][5] >= T_fix][:24]
        if len(sel) < 8:
            continue
        ank, toe, lens, sides, txt = collate_batch(motions, text_embs, val_entries, sel, device)
        ank, toe, lens = ank[:, :T_fix], toe[:, :T_fix], torch.full_like(lens, T_fix)
        g = model_s1.smpl_mean[sides]
        f, e = model_s1.compatibility(ank, toe, g, lens)
        ini, edge = model_s1.contact_prior(txt, g, sides, T_fix)
        gamma, xi = marginals(ini, f, edge + e, lens)
        # Moment-matched first-order Markov projection of the mixture
        g_pool = gamma.double().mean(dim=0, keepdim=True)  # [1, T, 7]
        x_pool = xi.double().mean(dim=0, keepdim=True)     # [1, T-1, 7, 7]
        pi_m = torch.log(g_pool[:, 0].clamp_min(1e-30))
        m_row = x_pool / g_pool[:, :-1, :, None].clamp_min(1e-30)
        m_row = m_row / m_row.sum(-1, keepdim=True).clamp_min(1e-30)
        edge_m = torch.log(m_row.clamp_min(1e-30))

        gen = torch.Generator(device=device).manual_seed(321)
        u_mix = torch.rand(len(sel), 4, T_fix, generator=gen, device=device, dtype=torch.float64).clamp(1e-7, 1 - 1e-7)
        oi, oe, _ = build_oracle_markov(gamma, xi, ini, edge, lens)
        mix_paths = sample_markov_crn(oi, oe, u_mix).cpu().numpy()
        u_proj = torch.rand(1, len(sel) * 4, T_fix, generator=gen, device=device, dtype=torch.float64).clamp(1e-7, 1 - 1e-7)
        proj_paths = sample_markov_crn(pi_m, edge_m, u_proj).cpu().numpy()

        lens_mix = [T_fix] * len(sel)
        res[kw] = {
            "n_motions": len(sel),
            "T_window": T_fix,
            "original_mixture": {
                "binary": compute_episode_audit([mix_paths[i] for i in range(len(sel))], lens_mix, GROUP_BINARY),
                "physical_3": compute_episode_audit([mix_paths[i] for i in range(len(sel))], lens_mix, GROUP_PHYSICAL),
            },
            "markov_projection": {
                "binary": compute_episode_audit([proj_paths[0]], [T_fix], GROUP_BINARY),
                "physical_3": compute_episode_audit([proj_paths[0]], [T_fix], GROUP_PHYSICAL),
            },
        }
        print(f"[MarkovProj {kw:5s} n={len(sel):2d}] bin<=3: mix={res[kw]['original_mixture']['binary']['ep_frac_le3f']*100:.1f}% "
              f"-> proj={res[kw]['markov_projection']['binary']['ep_frac_le3f']*100:.1f}% | "
              f"phys<=3: mix={res[kw]['original_mixture']['physical_3']['ep_frac_le3f']*100:.1f}% "
              f"-> proj={res[kw]['markov_projection']['physical_3']['ep_frac_le3f']*100:.1f}%", flush=True)
    return res


@torch.no_grad()
def run_laterality_audit(c_s1, c_s2, val_data, val_entries, text_embs, clip_model, device):
    """Full dataset caption breakdown, posterior target responsiveness, layer trace, and counterfactual swaps."""
    # 1. Full train & val laterality category counts (all captions!)
    cat_counts = {}
    for split, sfile in (("train", "train.txt"), ("val", "val.txt")):
        cmap = load_caption_strings_for_split(sfile)
        cnt = Counter()
        for mid, caps in cmap.items():
            for cap in caps:
                side, cat = classify_laterality_caption(cap)
                if cat is not None:
                    cnt[cat] += 1
        cat_counts[split] = dict(cnt)

    # 2. Posterior target responsiveness on real val laterality examples (first captions)
    vmap = load_caption_strings_for_split("val.txt")
    motions = val_data["motions"]
    lat_by_cat = defaultdict(list)
    for k in range(0, len(val_entries), 2):
        ei = val_entries[k]
        mid = motions[ei[0]]["mid"]
        cap = vmap.get(mid, [""])[0]
        side, cat = classify_laterality_caption(cap)
        if side is not None:
            lat_by_cat[cat].append((k, side, mid))

    post_resp = {}
    for cat, items in lat_by_cat.items():
        if not items:
            continue
        gr_inst, gr_contra, lm_r_list = [], [], []
        for k, side, mid in items[:40]:
            ank, toe, lens, sides, txt = collate_batch(motions, text_embs, val_entries, [k, k + 1], device)
            g = c_s1.smpl_mean[sides]
            f, e = c_s1.compatibility(ank, toe, g, lens)
            ini, edge = c_s1.contact_prior(txt, g, sides, ank.shape[1])
            gamma, _ = marginals(ini, f, edge + e, lens)
            gl = float((1.0 - gamma[0, :, 0]).mean().item())
            gr = float((1.0 - gamma[1, :, 0]).mean().item())
            if side == "left":
                gr_inst.append(gl); gr_contra.append(gr); lm_r_list.append(gl - gr)
            else:
                gr_inst.append(gr); gr_contra.append(gl); lm_r_list.append(gr - gl)
        post_resp[cat] = {
            "n_val_checked": len(lm_r_list),
            "instructed_grounded_mean": float(np.mean(gr_inst)),
            "contralateral_grounded_mean": float(np.mean(gr_contra)),
            "signed_instructed_minus_contra": float(np.mean(lm_r_list)),
        }
        print(f"[LatPost {cat:18s} n={len(lm_r_list):2d}] inst={post_resp[cat]['instructed_grounded_mean']:.3f} "
              f"contra={post_resp[cat]['contralateral_grounded_mean']:.3f} diff={post_resp[cat]['signed_instructed_minus_contra']:+.3f}", flush=True)

    # 3. Layer-by-layer trace & single-input counterfactual swaps on matched L/R prompts
    prompt_pairs = [
        ("balance", "A person balances on their left leg.", "A person balances on their right leg."),
        ("stand_one", "A person stands on the left foot.", "A person stands on the right foot."),
        ("lift", "A person lifts their left leg.", "A person lifts their right leg."),
        ("kick", "A person kicks forward with the left foot.", "A person kicks forward with the right foot."),
    ]
    g_pair = c_s2.smpl_mean.to(device)  # [2, 6]
    T = 100
    cp = c_s2.contact_prior
    layer_trace = {}
    for pname, pL, pR in prompt_pairs:
        tok = clip.tokenize([pL, pR], truncate=True).to(device)
        emb = clip_model.encode_text(tok).float()  # [2, 512]
        cos_clip = float(torch.nn.functional.cosine_similarity(emb[0:1], emb[1:2]).item())
        l2_clip = float((emb[0] - emb[1]).norm().item() / (emb[0].norm().item() + 1e-8))

        tp = cp.text_projection(emb)
        l2_tp = float((tp[0] - tp[1]).norm().item() / (tp[0].norm().item() + 1e-8))

        # Feed (pL, side=0) vs (pR, side=0) to isolate linguistic laterality
        sd0 = torch.tensor([0, 0], device=device)
        sd1 = torch.tensor([1, 1], device=device)
        g0 = g_pair[0:1].expand(2, -1)
        g1 = g_pair[1:2].expand(2, -1)

        from models.foot_contact.geometry_distributions import _sinusoidal_positions
        def _run_hidden(tx_emb, gm, sd):
            h = cp.text_projection(tx_emb) + cp.geometry_projection(gm) + cp.side_embedding(sd)
            h = h[:, None].expand(-1, T, -1)
            h = cp.encoder(h + _sinusoidal_positions(T, h.shape[-1], h.device, h.dtype)[None])
            il = cp.init_head(h[:, 0])
            el = cp.edge_head(h[:, 1:]).view(len(h), T - 1, 7, 7)
            ilp = torch.log_softmax(il, -1)
            elp = torch.log_softmax(el, -1)
            pm = prior_marginals(ilp.double().cpu().numpy(), elp.double().cpu().numpy())
            return h, il, el, pm

        h_t, il_t, el_t, pm_t = _run_hidden(emb, g0, sd0)
        # Foot-side embedding swap (fixed pL, side 0 vs 1)
        h_s, il_s, el_s, pm_s = _run_hidden(emb[0:1].expand(2, -1), g0, torch.tensor([0, 1], device=device))
        # Geometry-side swap (fixed pL, fixed side 0, geom 0 vs 1)
        h_g, il_g, el_g, pm_g = _run_hidden(emb[0:1].expand(2, -1), g_pair, sd0)

        def _rel(a, b):
            return float((a - b).norm().item() / (a.norm().item() + 1e-8))

        layer_trace[pname] = {
            "clip_cos": cos_clip,
            "rel_l2_text_swap": {
                "clip": l2_clip,
                "text_proj": l2_tp,
                "transformer_h": _rel(h_t[0], h_t[1]),
                "init_logits": _rel(il_t[0], il_t[1]),
                "edge_logits": _rel(el_t[0], el_t[1]),
                "grounded_diff_abs": float(np.abs((1 - pm_t[0, :, 0]) - (1 - pm_t[1, :, 0])).mean()),
            },
            "rel_l2_side_emb_swap": {
                "transformer_h": _rel(h_s[0], h_s[1]),
                "init_logits": _rel(il_s[0], il_s[1]),
                "edge_logits": _rel(el_s[0], el_s[1]),
                "grounded_diff_abs": float(np.abs((1 - pm_s[0, :, 0]) - (1 - pm_s[1, :, 0])).mean()),
            },
            "rel_l2_geom_side_swap": {
                "transformer_h": _rel(h_g[0], h_g[1]),
                "grounded_diff_abs": float(np.abs((1 - pm_g[0, :, 0]) - (1 - pm_g[1, :, 0])).mean()),
            },
        }
        print(f"[LatSwap {pname:10s}] text_gr_diff={layer_trace[pname]['rel_l2_text_swap']['grounded_diff_abs']:.4f} "
              f"side_gr_diff={layer_trace[pname]['rel_l2_side_emb_swap']['grounded_diff_abs']:.4f} "
              f"geom_gr_diff={layer_trace[pname]['rel_l2_geom_side_swap']['grounded_diff_abs']:.4f}", flush=True)

    return {"full_dataset_caption_counts": cat_counts, "posterior_target_responsiveness": post_resp, "layer_trace_and_swaps": layer_trace}


@torch.no_grad()
def run_temporal_prompts(c_s2, clip_model, device):
    prompts = {
        "stand": "A person stands still.",
        "walk": "A person walks forward.",
        "walk_then_stop": "A person walks forward and then stops.",
        "stand_then_walk": "A person stands still and then walks forward.",
        "walk_then_run": "A person walks forward and then runs.",
        "run_then_walk": "A person runs forward and then walks.",
        "jump_once": "A person jumps once and lands.",
        "jump_repeat": "A person jumps repeatedly.",
    }
    T = 100
    g = c_s2.smpl_mean.to(device)
    names = list(prompts.keys())
    embs = clip_model.encode_text(clip.tokenize([prompts[k] for k in names], truncate=True).to(device)).float()
    trajs = {}
    for i, nm in enumerate(names):
        e2 = embs[i:i + 1].expand(2, -1)
        sd = torch.tensor([0, 1], device=device)
        ini, edge = c_s2.contact_prior(e2, g, sd, T)
        pm = prior_marginals(ini.double().cpu().numpy(), edge.double().cpu().numpy())  # [2, T, 7]
        gr_l = 1.0 - pm[0, :, 0]
        gr_r = 1.0 - pm[1, :, 0]
        sim_air = pm[0, :, 0] * pm[1, :, 0]
        trajs[nm] = {
            "gr_L": gr_l.tolist(),
            "gr_R": gr_r.tolist(),
            "sim_air": sim_air.tolist(),
            "mean_gr_L": float(gr_l.mean()),
            "early_mid_late_L": [float(gr_l[:33].mean()), float(gr_l[33:67].mean()), float(gr_l[67:].mean())],
            "mean_sim_air": float(sim_air.mean()),
        }
    # Reversed order CLIP similarity & trajectory difference
    pairs = [("walk_then_stop", "stand_then_walk"), ("walk_then_run", "run_then_walk")]
    rev = {}
    for a, b in pairs:
        ia, ib = names.index(a), names.index(b)
        cos = float(torch.nn.functional.cosine_similarity(embs[ia:ia + 1], embs[ib:ib + 1]).item())
        l1 = float(np.abs(np.array(trajs[a]["gr_L"]) - np.array(trajs[b]["gr_L"])).mean())
        rev[f"{a}_vs_{b}"] = {"clip_cos": cos, "gr_L_mean_abs_diff": l1}
        print(f"[RevOrder {a} vs {b}] clip_cos={cos:.4f} gr_L_L1={l1:.4f}", flush=True)
    return {"trajectories": trajs, "reversed_order": rev}


def make_plots(dur_audit, temp_out):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Temporal prompt full trajectories
    tr = temp_out["trajectories"]
    xs = np.arange(100) / FPS
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2), sharex=True, sharey=True)
    for ax, (nm, d) in zip(axes.ravel(), tr.items()):
        ax.plot(xs, d["gr_L"], label="Left P(gr)", lw=1.6)
        ax.plot(xs, d["gr_R"], label="Right P(gr)", lw=1.3, ls="--")
        ax.plot(xs, d["sim_air"], label="P(both air)", lw=1.2, ls=":", color="k")
        ax.set_title(f"{nm} (gr={d['mean_gr_L']:.2f})", fontsize=9)
        ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.text(0.5, 0.01, "Time (s)", ha="center", fontsize=10)
    fig.text(0.01, 0.5, "Probability", va="center", rotation="vertical", fontsize=10)
    fig.suptitle("Arm C (Full-Dataset Frozen Likelihood) — Complete Prior Probability Trajectories", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "temporal_prompt_trajectories.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Exit hazard curves (prior vs posterior for binary & physical_3 in Arm C)
    dc = dur_audit["C_full_frozen"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ds = np.arange(1, 11)
    for ax, key, title in ((axes[0], "binary", "Binary Grounded/Air Exit Hazard"),
                           (axes[1], "physical_3", "Physical (Air/Stick/Slide) Exit Hazard")):
        hp = [dc["prior_LL"][key]["exit_hazard_d1_10"][str(d)] or np.nan for d in ds]
        hq = [dc["posterior_OO"][key]["exit_hazard_d1_10"][str(d)] or np.nan for d in ds]
        ax.plot(ds, hp, "o-", label="Prior (LL)")
        ax.plot(ds, hq, "s--", label="Posterior (OO)")
        ax.set_title(title); ax.set_xlabel("Elapsed duration d (frames)")
        ax.set_ylabel("h(d) = P(D=d | D>=d)"); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exit_hazards_C.png", dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    SERVER_ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed = 3407

    mean, cov, _, _ = load_smpl_buffers()
    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()
    val_data = torch.load(DATA_STORE / "val_data.pt", map_location="cpu", weights_only=False)
    text_embs = torch.load(DATA_STORE / "caption_embs.pt", map_location="cpu", weights_only=False)["text_embs_fp16"]
    val_entries = make_entries(val_data, val_mode=True)
    val_batches = build_length_buckets(val_entries, 64, seed=0)

    # Audit contamination in previous within-batch roll(2, dims=0)
    contam = audit_derangement_contamination(val_data, val_entries, val_batches)
    print(f"Previous roll(2) contamination: same_src={contam['same_canonical_source_frac']*100:.2f}% "
          f"same_cap={contam['same_caption_id_frac']*100:.2f}%", flush=True)

    models_s1 = {
        "A_512": load_config_a(BASE_STORE / f"A_stage1_{seed}.pt", mean, cov, device),
        "B_full_learned": load_config_a(B_STORE / f"A_full_stage1_best_{seed}.pt", mean, cov, device),
        "C_full_frozen": load_config_a(C_STORE / f"C_frozen_stage1_best_{seed}.pt", mean, cov, device),
    }
    models_s2 = {
        "A_512": load_config_a(BASE_STORE / f"A_stage2_{seed}.pt", mean, cov, device),
        "B_full_learned": load_config_a(B_STORE / f"A_full_stage2_best_{seed}.pt", mean, cov, device),
        "C_full_frozen": load_config_a(C_STORE / f"C_frozen_stage2_best_{seed}.pt", mean, cov, device),
    }

    summary, dur_audit, oracle_out, subset = eval_corrected_val_and_oracles(
        models_s1, models_s2, val_data, val_entries, val_batches, text_embs, device
    )
    summary["previous_roll2_contamination"] = contam
    markov_out = run_markov_projection_audit(models_s1["C_full_frozen"], val_data, val_entries, text_embs, device)
    lat_out = run_laterality_audit(models_s1["C_full_frozen"], models_s2["C_full_frozen"],
                                   val_data, val_entries, text_embs, clip_model, device)
    temp_out = run_temporal_prompts(models_s2["C_full_frozen"], clip_model, device)

    (OUT_DIR / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT_DIR / "DURATION_AUDIT.json").write_text(json.dumps(dur_audit, indent=2) + "\n")
    (OUT_DIR / "ORACLE_COMPARISON.json").write_text(json.dumps(oracle_out, indent=2) + "\n")
    (OUT_DIR / "MARKOV_PROJECTION_AUDIT.json").write_text(json.dumps(markov_out, indent=2) + "\n")
    (OUT_DIR / "LATERALITY_AUDIT.json").write_text(json.dumps(lat_out, indent=2) + "\n")
    (OUT_DIR / "TEMPORAL_PROMPTS.json").write_text(json.dumps(temp_out, indent=2) + "\n")

    # Export compact offline NPZ artifact
    npz_path = SERVER_ART / "diag_subset_C_seed3407.npz"
    np.savez_compressed(npz_path, **subset)
    h = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    (ART_DIR / "ARTIFACT_MANIFEST.json").write_text(json.dumps({
        "server_path": str(npz_path),
        "size_mb": round(npz_path.stat().st_size / 1e6, 2),
        "sha256": h,
        "n_foot_seqs": int(len(subset["lengths"])),
    }, indent=2) + "\n")
    print(f"Saved offline NPZ {npz_path} ({npz_path.stat().st_size/1e6:.2f} MB, sha256={h[:16]}...)", flush=True)

    make_plots(dur_audit, temp_out)
    print("\n=== CORRECTED DIAGNOSTICS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
