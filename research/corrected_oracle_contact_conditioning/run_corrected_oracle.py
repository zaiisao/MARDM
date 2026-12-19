"""Corrected Oracle Contact-Conditioning Experiment: S2-B vs. Corrected P0 vs. Corrected J3.

Tests whether the recovered aligned-local contact-conditioning pathway in P0 and J3
translates manually specified coherent contact sequences into corresponding motion.

No training, no new losses, no post-generation optimization, no reverse-diffusion guidance.
"""

import json
import random
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.geometry import FPS, support_point_positions
from models.foot_contact.semantics import STICK, classify_contact_transitions
from utils.motion_process import recover_from_ric
from train_physmard import load_generator

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
AE_PATH = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
S2B_PATH = Path("/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar")
P0_PATH = Path("/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt")
J3_PATH = Path("/disk4/jaehoon/physmard_scheme1_joint_training_20261216/J3/checkpoint_001000.pt")
OUT_DIR = ROOT / "research" / "corrected_oracle_contact_conditioning" / "results"

LEFT_ANKLE, LEFT_TOE = 7, 10
RIGHT_ANKLE, RIGHT_TOE = 8, 11
FEET_IDX = [7, 8, 10, 11]
T_FRAMES = 100
LAT_LEN = 25
N_SEEDS = 16
PROMPT = "A person walks forward."


def build_manual_walking_oracle(T=T_FRAMES):
    st = np.zeros((2, T), dtype=np.int64)
    cycle = 24
    for t in range(T):
        for side, offset in ((0, 0), (1, cycle // 2)):
            ph = (t + offset) % cycle
            st[side, t] = 1 if ph < 12 else (5 if ph < 14 else 0)
    return st


def eval_against_manual_ref(world, manual_st, geom_2):
    B, T = world.shape[:2]
    device = world.device
    prev_st = torch.arange(7, device=device)[:, None]
    cur_st = torch.arange(7, device=device)[None, :]
    tmat = classify_contact_transitions(prev_st, cur_st).cpu().numpy()
    sup_ids = [1, 1, 1, 1, 1, 2, 2]
    w_np = world.detach().cpu().numpy()

    stick_v, air_sw_v, root_spds, wb_spds, jerks = [], [], [], [], []
    for i in range(B):
        wi = w_np[i]
        v = np.diff(wi, axis=0) * FPS
        root_spds.append(float(np.linalg.norm(v[:, 0, [0, 2]], axis=-1).mean()))
        wb_spds.append(float(np.linalg.norm(v, axis=-1).mean()))
        jrk = np.diff(wi[:, FEET_IDX], n=3, axis=0) * (FPS ** 3)
        jerks.append(float(np.linalg.norm(jrk, axis=-1).mean()))
        wt = torch.from_numpy(wi).to(device).unsqueeze(0)
        for side, (ai, ti_j) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
            pts = support_point_positions(wt[:, :, ai], wt[:, :, ti_j], geom_2[side:side+1])[0].cpu().numpy()
            s_seq = manual_st[side]
            tc = tmat[s_seq[:-1], s_seq[1:]]
            for t in range(T - 1):
                sp = sup_ids[int(s_seq[t + 1])]
                spd_cm = float(np.linalg.norm((pts[t + 1, sp] - pts[t, sp])[[0, 2]]) * FPS * 100.0)
                if tc[t] == STICK:
                    stick_v.append(spd_cm)
                if s_seq[t] == 0 and s_seq[t + 1] == 0:
                    air_sw_v.append(spd_cm / 100.0)
    return {
        "manual_stick_cm_s": float(np.mean(stick_v)),
        "manual_air_swing_m_s": float(np.mean(air_sw_v)),
        "root_speed_m_s": float(np.mean(root_spds)),
        "whole_body_speed_m_s": float(np.mean(wb_spds)),
        "foot_jerk_m_s3": float(np.mean(jerks)),
    }


def load_model(arm_name, device):
    if arm_name == "S2-B":
        m = physmard_manuscript(ae_dim=512, cond_mode="text", prediction="xstart",
                                use_kl=False, contact_conditioning=True).to(device)
        b = torch.load(S2B_PATH, map_location="cpu", weights_only=False)
        res = m.load_state_dict(b["ema_mardm"], strict=False)
        return m.eval().requires_grad_(False), len(res.unexpected_keys)
    m = physmard_manuscript(ae_dim=512, cond_mode="text", prediction="xstart",
                            use_kl=False, contact_conditioning=True,
                            contact_attention_mode="aligned_local").to(device)
    load_generator(m, S2B_PATH, P0_PATH)
    unexp = 0
    if arm_name == "Corrected_J3":
        saved = torch.load(J3_PATH, map_location="cpu", weights_only=False)
        res = m.load_state_dict(saved["ema_contact"], strict=False)
        unexp = len(res.unexpected_keys)
    return m.eval().requires_grad_(False), unexp


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    nat_mean = torch.from_numpy(np.load(DATA_ROOT / "Mean.npy")[:67].astype(np.float32)).to(device)
    nat_std = torch.from_numpy(np.load(DATA_ROOT / "Std.npy")[:67].astype(np.float32)).to(device)
    ae = AE_models["AE_Model"](input_width=67).to(device).eval()
    ae.load_state_dict(torch.load(AE_PATH, map_location="cpu", weights_only=False)["ae"], strict=True)
    ae.requires_grad_(False)

    manual_st = build_manual_walking_oracle(T_FRAMES)
    shifted_st = np.roll(manual_st, 12, axis=1)
    rng = np.random.default_rng(2026)
    shuffled_st = manual_st[:, rng.permutation(T_FRAMES)]
    geom_2 = torch.zeros(2, 6, device=device)
    geom_2[:, 0] = 0.05; geom_2[:, 1] = 0.05; geom_2[:, 2] = 0.12
    geom_b = geom_2.reshape(1, 12).expand(N_SEEDS, 12).contiguous()

    arms = [
        ("1_uncond", None),
        ("3_manual", manual_st),
        ("4_shifted", shifted_st),
        ("5_shuffled", shuffled_st),
    ]

    results = {}
    for ckpt_name in ("S2-B", "Corrected_P0", "Corrected_J3"):
        print(f"\n================ {ckpt_name} ================", flush=True)
        model, unexp = load_model(ckpt_name, device)
        print(f"  loaded (unexpected={unexp})", flush=True)
        results[ckpt_name] = {"unexpected_keys": unexp}
        for cfg in (1.0, 4.5):
            print(f"  --- CFG={cfg} ---", flush=True)
            results[ckpt_name][f"cfg{cfg}"] = {}
            lat_ref = None
            w_ref = None
            for aname, st_np in arms:
                random.seed(3407); np.random.seed(3407); torch.manual_seed(3407); torch.cuda.manual_seed_all(3407)
                caps = [PROMPT] * N_SEEDS
                ll = torch.full((N_SEEDS,), LAT_LEN, device=device, dtype=torch.long)
                if st_np is None:
                    g_in, s_in = None, None
                else:
                    g_in = geom_b
                    s_in = torch.from_numpy(st_np).to(device).unsqueeze(0).expand(N_SEEDS, 2, T_FRAMES).contiguous()
                with torch.inference_mode():
                    z = model.generate(caps, ll, timesteps=18, cond_scale=cfg, temperature=1.0,
                                       geometry=g_in, contact_states=s_in)
                    dec = model.decoder_time_major(ae.decode(z)).float()
                    w = recover_from_ric(dec * nat_std + nat_mean, 22)
                if lat_ref is None:
                    lat_ref, w_ref = z.clone(), w.clone()
                lat_diff = float((z - lat_ref).norm(dim=-1).mean().item())
                pos_diff = float((w - w_ref).norm(dim=-1).mean().item())
                ev = eval_against_manual_ref(w, manual_st, geom_2)
                ev["latent_diff_vs_uncond"] = lat_diff
                ev["world_pos_diff_vs_uncond_m"] = pos_diff
                results[ckpt_name][f"cfg{cfg}"][aname] = ev
                print(f"    {aname:12s}: m_stick={ev['manual_stick_cm_s']:5.2f} cm/s | root={ev['root_speed_m_s']:.3f} | "
                      f"air_sw={ev['manual_air_swing_m_s']:.3f} | z_diff={lat_diff:.3f} | pos_diff={pos_diff:.3f} m", flush=True)
        del model
        torch.cuda.empty_cache()

    (OUT_DIR / "corrected_oracle_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== CORRECTED ORACLE CONTACT-CONDITIONING COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
