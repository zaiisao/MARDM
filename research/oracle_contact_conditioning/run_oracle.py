"""Oracle Contact-Conditioning Experiment on eligible native contact-conditioned MARDM (S2-B it003000.tar).

Bypasses the learned contact prior by supplying contact sequences directly to mardm.generate(..., geometry=..., contact_states=...).
Arms on the 64-motion held-out panel (MAR=18, DDPM50, CFG in {1.0, 4.5}):
  A: Learned prior (exact saved P3 MLP prior, strict=True)
  C: Recorded oracle (contact states inferred on recorded motion using frozen P3 likelihood)
  D: Shuffled oracle (temporally shuffled C preserving exact per-frame state occupancy)
  E: Unconditioned (geometry=None, contact_states=None)

Note: CAWD-MARDM checkpoints lack a trained contact-conditioning pathway and are explicitly marked INELIGIBLE.
No training, no refitting, no architecture changes.
"""

import hashlib
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import clip
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact.geometry import FPS, support_point_positions
from models.foot_contact.likelihood import PhysicalObservationLikelihood
from models.foot_contact.semantics import STICK, SLIDE, FREE, classify_contact_transitions
from utils.motion_process import recover_from_ric
from research.cawd_mardm_baseline.train_cawd_mardm import physical_metrics

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
NAT_PRE_AE_CKPT = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
S2B_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar")
P3_LIK_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt")
PRIOR_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/eq129_p3_adaptation_v2/geometry_contact_prior_best.pt")
PANEL_PATH = ROOT / "research" / "historical-physical-evaluation" / "dev_panel_256.json"
OUT_DIR = ROOT / "research" / "oracle_contact_conditioning" / "results"

LEFT_ANKLE, LEFT_TOE = 7, 10
RIGHT_ANKLE, RIGHT_TOE = 8, 11


class SavedMLPPrior(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(524, 256), torch.nn.GELU(),
            torch.nn.Linear(256, 256), torch.nn.GELU(),
        )
        self.initial = torch.nn.Linear(256, 14)
        self.transition = torch.nn.Linear(256, 98)

    def forward(self, text_1, geom_2, frames):
        inp = torch.cat([text_1.view(1, 512), geom_2.reshape(1, 12)], dim=-1)
        h = self.trunk(inp)
        init_lp = torch.log_softmax(self.initial(h).view(2, 7), dim=-1)
        edge_1 = torch.log_softmax(self.transition(h).view(2, 1, 7, 7), dim=-1)
        return init_lp, edge_1.expand(2, frames - 1, 7, 7)


def sample_prior_states(prior, clip_model, caption, geom_2, L, seed, device):
    with torch.no_grad():
        tok = clip.tokenize([caption], truncate=True).to(device)
        t_emb = clip_model.encode_text(tok).float()
        init_lp, edge_lp = prior(t_emb, geom_2, L)
        p0, pe = init_lp.exp(), edge_lp.exp()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    st = torch.zeros(2, L, dtype=torch.long, device=device)
    for side in range(2):
        cur = int(torch.multinomial(p0[side], 1, generator=gen).item())
        st[side, 0] = cur
        for t in range(L - 1):
            cur = int(torch.multinomial(pe[side, t, cur], 1, generator=gen).item())
            st[side, t + 1] = cur
    return st


def eval_supplied_state_physics(world_list, supplied_states_list, lik, geom_val, device):
    """Evaluate sticking/sliding/free horizontal foot velocities using the SUPPLIED contact states."""
    prev_st = torch.arange(7, device=device)[:, None]
    cur_st = torch.arange(7, device=device)[None, :]
    tmat = classify_contact_transitions(prev_st, cur_st).cpu().numpy()
    sup_ids = [1, 1, 1, 1, 1, 2, 2]

    stick_v, slide_v, free_v = [], [], []
    agree_frames, total_frames = 0, 0
    for w, st_np in zip(world_list, supplied_states_list):
        L = len(w)
        wt = torch.from_numpy(w.astype(np.float32)).to(device).unsqueeze(0)
        geom = geom_val[:1]
        lens = torch.tensor([L], device=device, dtype=torch.long)
        for side, (ai, ti) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
            ank, toe = wt[:, :, ai], wt[:, :, ti]
            pts = support_point_positions(ank, toe, geom)[0].cpu().numpy()  # [L, 3, 3]
            s_seq = st_np[side, :L]
            tc = tmat[s_seq[:-1], s_seq[1:]]
            # Support point velocity (cm/s)
            for t in range(L - 1):
                sp = sup_ids[int(s_seq[t + 1])]
                spd = float(np.linalg.norm((pts[t + 1, sp] - pts[t, sp])[[0, 2]]) * FPS * 100.0)
                if tc[t] == STICK:
                    stick_v.append(spd)
                elif tc[t] == SLIDE:
                    slide_v.append(spd)
                else:
                    free_v.append(spd)
            with torch.no_grad():
                f_ll, _ = lik.compatibility(ank, toe, geom, lens)
                inf_s = f_ll[0].argmax(dim=-1).cpu().numpy()
            agree_frames += int((inf_s == s_seq).sum())
            total_frames += L

    def _s(vals):
        if not vals:
            return {"count": 0, "mean": None, "q50": None, "q90": None, "gt5": None, "gt10": None, "gt20": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(a)), "mean": float(a.mean()),
            "q50": float(np.percentile(a, 50)), "q90": float(np.percentile(a, 90)),
            "gt5": float((a > 5.0).mean()), "gt10": float((a > 10.0).mean()), "gt20": float((a > 20.0).mean()),
        }

    return {
        "supplied_stick_cm_s": _s(stick_v),
        "supplied_slide_cm_s": _s(slide_v),
        "supplied_free_cm_s": _s(free_v),
        "supplied_vs_inferred_agreement": float(agree_frames / max(total_frames, 1)),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    nat_mean = torch.from_numpy(np.load(DATA_ROOT / "Mean.npy")[:67].astype(np.float32)).to(device)
    nat_std = torch.from_numpy(np.load(DATA_ROOT / "Std.npy")[:67].astype(np.float32)).to(device)

    ae = AE_models["AE_Model"](input_width=67).to(device).eval()
    ae.load_state_dict(torch.load(NAT_PRE_AE_CKPT, map_location="cpu", weights_only=False)["ae"], strict=True)

    # Load S2-B with contact_conditioning=True (zero unexpected keys!)
    mardm = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="text", prediction="xstart", contact_conditioning=True).to(device).eval()
    s2b_blob = torch.load(S2B_CKPT, map_location="cpu", weights_only=False)
    load_res = mardm.load_state_dict(s2b_blob["ema_mardm"], strict=False)
    print(f"Loaded S2-B (contact_conditioning=True): missing={len(load_res.missing_keys)} (clip_model), unexpected={len(load_res.unexpected_keys)}", flush=True)

    # Frozen P3 likelihood & prior
    lik_blob = torch.load(P3_LIK_CKPT, map_location="cpu", weights_only=False)["state_dict"]
    lik = PhysicalObservationLikelihood().to(device).eval()
    lik.load_state_dict({k: lik_blob[k] for k in lik.state_dict().keys() if k in lik_blob}, strict=True)

    prior = SavedMLPPrior().to(device).eval()
    prior.load_state_dict(torch.load(PRIOR_CKPT, map_location="cpu", weights_only=False)["prior"], strict=True)
    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()

    panel_items = json.loads(PANEL_PATH.read_text())["items"][:64]
    geom_default = torch.zeros(2, 6, device=device)
    geom_default[:, 0] = 0.05; geom_default[:, 1] = 0.05; geom_default[:, 2] = 0.12

    # Precompute supplied contact states for Arms A, C, D on all 64 motions
    states_A, states_C, states_D = [], [], []
    for i, r in enumerate(panel_items):
        arr = np.load(DATA_ROOT / "new_joint_vecs" / f"{r['motion_id']}.npy")[:, :67].astype(np.float32)
        L = (min(int(r["frames"]), len(arr)) // 4) * 4
        # Arm A: learned prior
        st_a = sample_prior_states(prior, clip_model, r["caption"], geom_default, L, 3407 + i, device)
        states_A.append(st_a.cpu().numpy())
        # Arm C: recorded oracle (frozen P3 likelihood)
        wt = recover_from_ric(torch.from_numpy(arr[:L]).to(device).unsqueeze(0), 22)
        lens = torch.tensor([L], device=device, dtype=torch.long)
        st_c = np.zeros((2, L), dtype=np.int64)
        with torch.no_grad():
            for side, (ai, ti) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
                f_ll, _ = lik.compatibility(wt[:, :, ai], wt[:, :, ti], geom_default[:1], lens)
                st_c[side] = f_ll[0].argmax(dim=-1).cpu().numpy()
        states_C.append(st_c)
        # Arm D: temporally shuffled C preserving exact frame-level state occupancy
        rng = np.random.default_rng(1000 + i)
        perm = rng.permutation(L)
        states_D.append(st_c[:, perm])

    arms = [("A_learned_prior", states_A), ("C_recorded_oracle", states_C), ("D_shuffled_oracle", states_D), ("E_unconditioned", None)]
    results = {"eligible_checkpoint": str(S2B_CKPT), "unexpected_keys": len(load_res.unexpected_keys),
               "ineligible_note": "CAWD-MARDM checkpoints have no trained contact-conditioning pathway.", "results": {}}

    for cfg in (1.0, 4.5):
        results["results"][f"cfg{cfg}"] = {}
        print(f"\n=== CFG={cfg} ===", flush=True)
        for arm_name, st_list in arms:
            world_list = []
            max_T = 196
            ric_out = np.zeros((len(panel_items), max_T, 67), dtype=np.float32)
            lens_out = np.zeros(len(panel_items), dtype=np.int32)
            for bi in range(0, len(panel_items), 8):
                batch = panel_items[bi : bi + 8]
                caps = [r["caption"] for r in batch]
                frames = torch.tensor([(int(r["frames"]) // 4) * 4 for r in batch], device=device, dtype=torch.long)
                lat_lens = frames // 4
                seed = int(batch[0]["paired_generation_seed"])
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

                if st_list is None:
                    g_in, s_in = None, None
                else:
                    max_f = int(frames.max().item())
                    s_in = torch.zeros(len(batch), 2, max_f, dtype=torch.long, device=device)
                    for j in range(len(batch)):
                        L = int(frames[j].item())
                        s_in[j, :, :L] = torch.from_numpy(st_list[bi + j][:, :L]).to(device)
                    g_in = geom_default.reshape(1, 12).expand(len(batch), 12).contiguous()

                with torch.inference_mode():
                    z = mardm.generate(caps, lat_lens, timesteps=18, cond_scale=cfg, temperature=1.0,
                                       geometry=g_in, contact_states=s_in)
                    dec = ae.decode_for_valid_lengths(z, lat_lens)
                    if dec.shape[-1] != 67 and dec.shape[1] == 67:
                        dec = dec.transpose(1, 2)
                    ric_b = dec * nat_std + nat_mean
                    world_b = recover_from_ric(ric_b, 22)
                for j in range(len(batch)):
                    L = int(frames[j].item())
                    lens_out[bi + j] = L
                    ric_out[bi + j, :L] = ric_b[j, :L].cpu().numpy()
                    world_list.append(world_b[j, :L].cpu().numpy())

            pm = physical_metrics(world_list)
            sup_eval = eval_supplied_state_physics(world_list, st_list if st_list is not None else states_C, lik, geom_default, device)
            results["results"][f"cfg{cfg}"][arm_name] = {"motion_metrics": pm, "supplied_state_eval": sup_eval}
            np.savez_compressed(OUT_DIR / f"gen_{arm_name}_cfg{cfg}.npz", ric=ric_out, lengths=lens_out,
                                motion_ids=np.asarray([r["motion_id"] for r in panel_items]))
            ss = sup_eval["supplied_stick_cm_s"]["mean"] or 0.0
            print(f"  {arm_name:20s}: sup_stick={ss:5.2f} cm/s | ng={pm['near_ground_speed_cm_s']['mean']:5.2f} cm/s | "
                  f"root={pm['root_speed_m_s']:.3f} | wb={pm['whole_body_speed_m_s']:.3f} | "
                  f"agree={sup_eval['supplied_vs_inferred_agreement']*100:.1f}%", flush=True)

    (OUT_DIR / "oracle_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== ORACLE CONTACT-CONDITIONING COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
