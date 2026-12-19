"""Frozen-checkpoint EMA vs Raw and padded-vs-unpadded encoder diagnostic for CAWD-MARDM."""

import json
import random
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.MARDM import MARDM_models
from utils.cawd_adapter import CAWDAdapter
from utils.motion_process import recover_from_ric
from research.cawd_mardm_baseline.train_cawd_mardm import physical_metrics

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
CAWD_AE_CKPT = Path("/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt")
CAWD_MARDM_CKPT = Path("/disk4/jaehoon/cawd_mardm_baseline_20261219/cawd_mardm_step003000.pt")
CAWD_STATS = ROOT / "research" / "cawd_ae" / "results" / "cawd_stats.npz"
PANEL_PATH = ROOT / "research" / "historical-physical-evaluation" / "dev_panel_256.json"
OUT_DIR = ROOT / "research" / "cawd_mardm_baseline" / "results"
FPS = 20.0
FEET_IDX = [7, 8, 10, 11]


def generate_panel(model, ae, adapter, panel_items, cfg_val, device):
    model.eval()
    world_list = []
    lengths_out = np.zeros(len(panel_items), dtype=np.int32)
    ric_out = np.zeros((len(panel_items), 196, 67), dtype=np.float32)
    for bi in range(0, len(panel_items), 8):
        batch = panel_items[bi : bi + 8]
        captions = [r["caption"] for r in batch]
        frames = torch.tensor([int(r["frames"]) for r in batch], device=device, dtype=torch.long)
        lat_lens = frames // 4
        seed = int(batch[0]["paired_generation_seed"])
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            z = model.generate(captions, lat_lens, timesteps=18, cond_scale=cfg_val, temperature=1.0)
            world_b, cawd_norm_b = adapter.decode_latents_to_world_joints(ae, z, lat_lens, frame_lengths=frames)
            ric_b = adapter.decode_cawd_norm_to_ric(cawd_norm_b, lengths=frames)
        for j in range(len(batch)):
            L = int(frames[j].item())
            lengths_out[bi + j] = L
            ric_out[bi + j, :L] = ric_b[j, :L].cpu().numpy()
            world_list.append(world_b[j, :L].cpu().numpy())
    return world_list, ric_out, lengths_out


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    adapter = CAWDAdapter(CAWD_STATS, lam=0.10).to(device)
    ae = AE_models["AE_Model"](input_width=67).to(device).eval()
    ae_blob = torch.load(CAWD_AE_CKPT, map_location="cpu", weights_only=False)
    ae.load_state_dict(ae_blob["ae"], strict=True)
    for p in ae.parameters():
        p.requires_grad_(False)

    # 1. Padded vs Unpadded AE encoding diagnostic on 32 variable-length val motions (< 196 frames)
    val_ids = [l.strip() for l in (DATA_ROOT / "val.txt").read_text().splitlines() if l.strip()]
    pad_samples = []
    for mid in val_ids:
        p = DATA_ROOT / "new_joint_vecs" / f"{mid}.npy"
        if not p.exists():
            continue
        arr = np.load(p)[:, :67].astype(np.float32)
        T = (arr.shape[0] // 4) * 4
        if 40 <= T <= 180:
            pad_samples.append((mid, arr[:T], T))
        if len(pad_samples) >= 32:
            break

    lat_int_diffs, lat_term_diffs = [], []
    pos_all_diffs, pos_tail_diffs = [], []
    fvel_all_diffs, fvel_tail_diffs = [], []

    with torch.no_grad():
        for mid, raw_np, T in pad_samples:
            raw_t = torch.from_numpy(raw_np).unsqueeze(0).to(device)
            lens = torch.tensor([T], device=device, dtype=torch.long)
            lat_lens = torch.tensor([T // 4], device=device, dtype=torch.long)

            # Unpadded encoding
            cawd_u = adapter.encode_ric_to_cawd_norm(raw_t, lengths=lens)
            z_u = ae.encode(cawd_u)  # [1, 512, T//4]
            w_u, _ = adapter.decode_latents_to_world_joints(ae, z_u, lat_lens, frame_lengths=lens)

            # Padded to 196 frames encoding (mimicking train_cawd_mardm.py)
            raw_p = torch.zeros((1, 196, 67), device=device, dtype=torch.float32)
            raw_p[0, :T] = raw_t[0]
            cawd_p = adapter.encode_ric_to_cawd_norm(raw_p, lengths=lens)
            z_p_full = ae.encode(cawd_p)
            z_p = z_p_full[:, :, : T // 4]
            w_p, _ = adapter.decode_latents_to_world_joints(ae, z_p, lat_lens, frame_lengths=lens)

            dz = (z_p - z_u)[0].cpu().numpy()  # [512, T//4]
            lat_int_diffs.append(np.sqrt(np.mean(dz[:, :-1] ** 2)))
            lat_term_diffs.append(np.sqrt(np.mean(dz[:, -1] ** 2)))

            dw = (w_p - w_u)[0].cpu().numpy()  # [T, 22, 3]
            pos_all_diffs.append(np.sqrt(np.mean(dw ** 2)))
            pos_tail_diffs.append(np.sqrt(np.mean(dw[-4:] ** 2)))

            dv = (np.diff(w_p[0].cpu().numpy(), axis=0) - np.diff(w_u[0].cpu().numpy(), axis=0)) * FPS
            fvel_all_diffs.append(np.sqrt(np.mean(dv[:, FEET_IDX] ** 2)))
            fvel_tail_diffs.append(np.sqrt(np.mean(dv[-4:, FEET_IDX] ** 2)))

    padding_diag = {
        "n_motions": len(pad_samples),
        "latent_rmse_interior_tokens": float(np.mean(lat_int_diffs)),
        "latent_rmse_terminal_token": float(np.mean(lat_term_diffs)),
        "world_pos_rmse_all_m": float(np.mean(pos_all_diffs)),
        "world_pos_rmse_last4_m": float(np.mean(pos_tail_diffs)),
        "foot_vel_rmse_all_m_s": float(np.mean(fvel_all_diffs)),
        "foot_vel_rmse_last4_m_s": float(np.mean(fvel_tail_diffs)),
    }
    print("=== PADDING DIAGNOSTIC ===")
    print(json.dumps(padding_diag, indent=2), flush=True)

    # 2. Raw vs EMA CAWD-MARDM generation at step 3,000 (CFG 1.0 and 4.5)
    panel_items = json.loads(PANEL_PATH.read_text())["items"][:64]
    blob = torch.load(CAWD_MARDM_CKPT, map_location="cpu", weights_only=False)
    gen_results = {}
    for variant, state_key in (("raw", "mardm"), ("ema", "ema_mardm")):
        model = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="text", prediction="xstart").to(device)
        model.load_state_dict(blob[state_key], strict=True)
        model.eval()
        gen_results[variant] = {}
        for cfg_val in (1.0, 4.5):
            print(f"\n=== Generating {variant} CFG={cfg_val} ===", flush=True)
            w_list, ric_arr, lens_arr = generate_panel(model, ae, adapter, panel_items, cfg_val, device)
            m = physical_metrics(w_list)
            gen_results[variant][f"cfg{cfg_val}"] = m
            print(f"  {variant} CFG={cfg_val}: near_ground={m['near_ground_speed_cm_s']['mean']:.2f} cm/s, "
                  f"root_spd={m['root_speed_m_s']:.3f} m/s, whole_body={m['whole_body_speed_m_s']:.3f} m/s, "
                  f"jerk={m['foot_jerk_mean_m_s3']:.2f} m/s^3", flush=True)
            if variant == "raw":
                np.savez_compressed(
                    OUT_DIR / f"cawd_mardm_raw_gen_cfg{cfg_val}.npz",
                    ric=ric_arr, lengths=lens_arr, motion_ids=np.asarray([r["motion_id"] for r in panel_items]),
                )

    out = {"padding_diagnostic": padding_diag, "generation_raw_vs_ema": gen_results}
    (OUT_DIR / "ema_and_padding_diagnostic.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== DIAGNOSTIC COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
