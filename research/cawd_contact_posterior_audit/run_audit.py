"""Frozen historical J3/P3 physical likelihood & contact-posterior audit on recorded, native S2-B, and CAWD-MARDM arrays.

No training, no objective modification, no motion regeneration.
"""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.distributions import Normal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.foot_contact.geometry import FPS, foot_frame, flat_ankle_to_toe_angle, support_point_positions
from models.foot_contact.likelihood import PhysicalObservationLikelihood
from models.foot_contact.semantics import SLIDE, STICK, FREE, classify_contact_transitions
from utils.motion_process import recover_from_ric

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
P3_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt")
PANEL_PATH = ROOT / "research" / "historical-physical-evaluation" / "dev_panel_256.json"
NAT_RES_DIR = ROOT / "research" / "cawd_bottleneck_investigation" / "results"
CAWD_RES_DIR = ROOT / "research" / "cawd_mardm_baseline" / "results"
OUT_DIR = ROOT / "research" / "cawd_contact_posterior_audit" / "results"

LEFT_ANKLE, LEFT_TOE = 7, 10
RIGHT_ANKLE, RIGHT_TOE = 8, 11


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_p3_likelihood(device):
    blob = torch.load(P3_CKPT, map_location="cpu", weights_only=False)
    sd = blob["state_dict"]
    lik = PhysicalObservationLikelihood().to(device).eval()
    lik_sd = {}
    for k in lik.state_dict().keys():
        if k in sd:
            lik_sd[k] = sd[k]
    lik.load_state_dict(lik_sd, strict=True)
    scales = {k: float(v.item()) for k, v in lik.scales().items()}
    return lik, scales, blob.get("update"), blob.get("arm")


def infer_exact_posteriors_and_observations(lik, world_np, lengths_np, device, shared_states=None, geom_val=None):
    """Run exact production PhysicalObservationLikelihood with uniform prior over 7 states (likelihood-based posterior).

    Returns per-frame residuals, support-point geometry, 7-state posterior probs, MAP states,
    transition classes, validity masks, and component NLLs (verified against lik.compatibility).
    """
    N, T, _, _ = world_np.shape
    lengths = torch.from_numpy(lengths_np).long().to(device)
    world = torch.from_numpy(world_np.astype(np.float32)).to(device)
    if geom_val is None:
        geom = torch.zeros(N, 6, device=device)
        geom[:, 0] = 0.05
        geom[:, 1] = 0.05
        geom[:, 2] = 0.12
    else:
        geom = torch.from_numpy(geom_val.astype(np.float32)).to(device)

    valid = (torch.arange(T, device=device)[None] < lengths[:, None])
    valid_e = (torch.arange(T - 1, device=device)[None] + 1) < lengths[:, None]
    support_ids = torch.tensor([1, 1, 1, 1, 1, 2, 2], device=device)
    sc = lik.scales()
    prev_st = torch.arange(7, device=device)[:, None]
    cur_st = torch.arange(7, device=device)[None, :]
    trans_cls_mat = classify_contact_transitions(prev_st, cur_st)

    # Storage: 2 feet
    posteriors = np.zeros((N, 2, T, 7), dtype=np.float32)
    map_states = np.zeros((N, 2, T), dtype=np.int8)
    heights_out = np.zeros((N, 2, T), dtype=np.float32)
    pitch_out = np.zeros((N, 2, T), dtype=np.float32)
    vel_xy_out = np.zeros((N, 2, T - 1, 2), dtype=np.float32)
    trans_cls_out = np.zeros((N, 2, T - 1), dtype=np.int8)
    h_nll_out = np.zeros((N, 2, T), dtype=np.float32)
    p_nll_out = np.zeros((N, 2, T), dtype=np.float32)
    v_nll_out = np.zeros((N, 2, T - 1), dtype=np.float32)
    max_parity_err = 0.0

    with torch.no_grad():
        for side_idx, (ank_i, toe_i) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
            ankle = world[:, :, ank_i]
            toe = world[:, :, toe_i]
            safe_ankle = torch.where(valid[..., None], ankle, torch.zeros_like(ankle))
            unit_x = torch.zeros_like(safe_ankle); unit_x[..., 0] = 1.0
            safe_toe = torch.where(valid[..., None], toe, safe_ankle + unit_x)

            # Production compatibility call for parity verification
            prod_frame_ll, prod_edge_ll = lik.compatibility(ankle, toe, geom, lengths)

            # Component breakdown (exact same math as models/foot_contact/likelihood.py)
            pts = support_point_positions(safe_ankle, safe_toe, geom)
            _, _, _, pitch = foot_frame(safe_ankle, safe_toe)
            heights = pts[..., 1][:, :, support_ids]  # [N, T, 7]
            state = torch.arange(7, device=device)
            airborne = state == 0
            flat = (state == 1) | (state == 2)
            hll = torch.where(
                airborne[None, None],
                Normal(sc["air_height_mean"], sc["air_height_sd"]).log_prob(heights),
                Normal(0.0, sc["contact_height_sd"]).log_prob(heights),
            )
            flat_target = flat_ankle_to_toe_angle(geom)
            pflat = Normal(flat_target[:, None, None], sc["flat_pitch_sd"]).log_prob(pitch)
            pother = Normal(sc["other_pitch_mean"], sc["other_pitch_sd"]).log_prob(pitch)
            pll = torch.where(flat[None, None], pflat.expand(-1, -1, 7), pother.expand(-1, -1, 7))
            err = float(((hll + pll) * valid[:, :, None] - prod_frame_ll).abs().max().item())
            max_parity_err = max(max_parity_err, err)

            v = (pts[:, 1:] - pts[:, :-1])[..., [0, 2]] * FPS  # [N, T-1, 3, 2]
            chosen_pt = support_ids[None, None, :].expand(N, T - 1, -1)
            vi = torch.gather(
                v[:, :, None].expand(-1, -1, 7, -1, -1),
                3,
                chosen_pt[..., None, None].expand(-1, -1, -1, 1, 2),
            ).squeeze(3)  # [N, T-1, 7, 2]

            # Likelihood-based 7-state posterior per frame (uniform prior)
            probs = torch.softmax(prod_frame_ll, dim=-1)
            st = torch.from_numpy(shared_states[:, side_idx]).long().to(device) if shared_states is not None else probs.argmax(dim=-1)

            b_idx = torch.arange(N, device=device)[:, None]
            t_idx = torch.arange(T, device=device)[None, :]
            te_idx = torch.arange(T - 1, device=device)[None, :]

            h_sel = heights[b_idx, t_idx, st]
            v_sel = vi[b_idx, te_idx, st[:, 1:]]  # [N, T-1, 2]
            tc = trans_cls_mat[st[:, :-1], st[:, 1:]]
            hn = -hll[b_idx, t_idx, st] * valid
            pn = -pll[b_idx, t_idx, st] * valid
            vn = -prod_edge_ll[b_idx, te_idx, st[:, :-1], st[:, 1:]] * valid_e

            posteriors[:, side_idx] = probs.cpu().numpy()
            map_states[:, side_idx] = st.cpu().numpy().astype(np.int8)
            heights_out[:, side_idx] = h_sel.cpu().numpy()
            pitch_out[:, side_idx] = pitch.squeeze(-1).cpu().numpy()
            vel_xy_out[:, side_idx] = v_sel.cpu().numpy()
            trans_cls_out[:, side_idx] = tc.cpu().numpy().astype(np.int8)
            h_nll_out[:, side_idx] = hn.cpu().numpy()
            p_nll_out[:, side_idx] = pn.cpu().numpy()
            v_nll_out[:, side_idx] = vn.cpu().numpy()

    return {
        "posteriors": posteriors,
        "states": map_states,
        "heights_m": heights_out,
        "pitch_rad": pitch_out,
        "vel_xy_m_s": vel_xy_out,
        "trans_cls": trans_cls_out,
        "height_nll": h_nll_out,
        "pitch_nll": p_nll_out,
        "vel_nll": v_nll_out,
        "valid_mask": valid.cpu().numpy(),
        "valid_edge_mask": valid_e.cpu().numpy(),
        "geom": geom.cpu().numpy(),
        "max_parity_err": max_parity_err,
    }


def summarize_obs(obs):
    vm = obs["valid_mask"][:, None, :]
    ve = obs["valid_edge_mask"][:, None, :]
    tc = obs["trans_cls"]
    spd_cm_s = np.linalg.norm(obs["vel_xy_m_s"], axis=-1) * 100.0
    stick_m = (tc == STICK) & ve
    slide_m = (tc == SLIDE) & ve
    free_m = (tc == FREE) & ve
    n_edges = float(ve.sum() * 2)

    def _stats(arr, m):
        vals = arr[m]
        if len(vals) == 0:
            return {"count": 0, "mean": None, "sd": None, "q50": None, "q90": None}
        return {
            "count": int(len(vals)),
            "mean": float(vals.mean()),
            "sd": float(vals.std()),
            "q50": float(np.percentile(vals, 50)),
            "q90": float(np.percentile(vals, 90)),
        }

    return {
        "transition_fractions": {
            "STICK": float(stick_m.sum() / max(n_edges, 1.0)),
            "SLIDE": float(slide_m.sum() / max(n_edges, 1.0)),
            "FREE": float(free_m.sum() / max(n_edges, 1.0)),
        },
        "height_nll_mean": float((obs["height_nll"] * vm).sum() / max(vm.sum() * 2, 1)),
        "pitch_nll_mean": float((obs["pitch_nll"] * vm).sum() / max(vm.sum() * 2, 1)),
        "vel_nll_mean": float((obs["vel_nll"] * ve).sum() / max(ve.sum() * 2, 1)),
        "stick_speed_cm_s": _stats(spd_cm_s, stick_m),
        "slide_speed_cm_s": _stats(spd_cm_s, slide_m),
        "free_speed_cm_s": _stats(spd_cm_s, free_m),
        "max_parity_err": obs["max_parity_err"],
    }


def load_world_from_npz(path):
    d = np.load(path)
    ric = d["ric"]
    lens = d["lengths"]
    N, T, _ = ric.shape
    w = recover_from_ric(torch.from_numpy(ric.astype(np.float32)), 22).numpy()
    return w, lens, d["motion_ids"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    lik, scales, p3_upd, p3_arm = load_p3_likelihood(device)
    print(f"Loaded P3 likelihood (arm={p3_arm}, update={p3_upd}): stick_sd={scales['stick_speed_sd']:.4f} m/s", flush=True)

    # Recorded 64-motion panel references
    panel_items = json.loads(PANEL_PATH.read_text())["items"][:64]
    max_T = 196
    rec_ric = np.zeros((64, max_T, 67), dtype=np.float32)
    rec_lens = np.zeros(64, dtype=np.int32)
    rec_mids = []
    for i, r in enumerate(panel_items):
        arr = np.load(DATA_ROOT / "new_joint_vecs" / f"{r['motion_id']}.npy")[:, :67].astype(np.float32)
        L = min(int(r["frames"]), len(arr), max_T)
        rec_ric[i, :L] = arr[:L]
        rec_lens[i] = L
        rec_mids.append(r["motion_id"])
    rec_world = recover_from_ric(torch.from_numpy(rec_ric), 22).numpy()
    np.savez_compressed(OUT_DIR / "recorded_panel_64.npz", ric=rec_ric, lengths=rec_lens, motion_ids=np.asarray(rec_mids))

    # Run recorded first to get shared reference-derived contact states
    rec_obs = infer_exact_posteriors_and_observations(lik, rec_world, rec_lens, device)
    shared_ref_states = rec_obs["states"]

    arrays = {
        "recorded": (rec_world, rec_lens, np.asarray(rec_mids)),
        "native_raw_cfg1.0": load_world_from_npz(NAT_RES_DIR / "native_s2b_raw_gen_cfg1.0.npz"),
        "native_raw_cfg4.5": load_world_from_npz(NAT_RES_DIR / "native_s2b_raw_gen_cfg4.5.npz"),
        "native_ema_cfg1.0": load_world_from_npz(NAT_RES_DIR / "native_s2b_ema_gen_cfg1.0.npz"),
        "native_ema_cfg4.5": load_world_from_npz(NAT_RES_DIR / "native_s2b_ema_gen_cfg4.5.npz"),
        "cawd_raw_cfg1.0": load_world_from_npz(CAWD_RES_DIR / "cawd_mardm_raw_gen_cfg1.0.npz"),
        "cawd_raw_cfg4.5": load_world_from_npz(CAWD_RES_DIR / "cawd_mardm_raw_gen_cfg4.5.npz"),
        "cawd_ema_cfg1.0": load_world_from_npz(CAWD_RES_DIR / "cawd_mardm_gen_cfg1.0.npz"),
        "cawd_ema_cfg4.5": load_world_from_npz(CAWD_RES_DIR / "cawd_mardm_gen_cfg4.5.npz"),
    }

    summaries = {}
    for name, (w, lens, mids) in arrays.items():
        # Match T=196 padding
        if w.shape[1] < max_T:
            wp = np.zeros((len(lens), max_T, 22, 3), dtype=np.float32)
            wp[:, :w.shape[1]] = w
            w = wp
        obs_ind = infer_exact_posteriors_and_observations(lik, w, lens, device, shared_states=None)
        obs_shr = infer_exact_posteriors_and_observations(lik, w, lens, device, shared_states=shared_ref_states)
        summaries[name] = {
            "independent_states": summarize_obs(obs_ind),
            "shared_ref_states": summarize_obs(obs_shr),
        }
        np.savez_compressed(
            OUT_DIR / f"obs_{name}.npz",
            motion_ids=mids, lengths=lens, geom=obs_ind["geom"],
            valid_mask=obs_ind["valid_mask"], valid_edge_mask=obs_ind["valid_edge_mask"],
            states_ind=obs_ind["states"], posteriors=obs_ind["posteriors"],
            trans_cls_ind=obs_ind["trans_cls"], heights_m=obs_ind["heights_m"],
            pitch_rad=obs_ind["pitch_rad"], vel_xy_m_s=obs_ind["vel_xy_m_s"],
            height_nll=obs_ind["height_nll"], pitch_nll=obs_ind["pitch_nll"], vel_nll=obs_ind["vel_nll"],
        )
        s_i = summaries[name]["independent_states"]
        print(f"  {name:18s}: STICK={s_i['transition_fractions']['STICK']*100:4.1f}% "
              f"SLIDE={s_i['transition_fractions']['SLIDE']*100:4.1f}% "
              f"FREE={s_i['transition_fractions']['FREE']*100:4.1f}% | "
              f"stick_spd={s_i['stick_speed_cm_s']['mean'] or 0:.2f} cm/s | "
              f"v_nll={s_i['vel_nll_mean']:.2f} | parity_err={s_i['max_parity_err']:.2e}", flush=True)

    provenance = {
        "p3_posterior_path": str(P3_CKPT),
        "p3_posterior_sha256": sha256_file(P3_CKPT),
        "p3_arm": p3_arm,
        "p3_update": int(p3_upd) if p3_upd is not None else None,
        "fitted_scales": scales,
    }
    (OUT_DIR / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (OUT_DIR / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print("\n=== CONTACT POSTERIOR AUDIT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
