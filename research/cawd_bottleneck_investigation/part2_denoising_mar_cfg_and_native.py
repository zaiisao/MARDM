"""Part 2: Matched native S2-B baseline comparison (step 3000, raw vs EMA, CFG 1.0 vs 4.5)."""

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
from utils.motion_process import recover_from_ric
from research.cawd_mardm_baseline.train_cawd_mardm import physical_metrics

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
NAT_PRE_AE_CKPT = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
NATIVE_S2B_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar")
PANEL_PATH = ROOT / "research" / "historical-physical-evaluation" / "dev_panel_256.json"
OUT_DIR = ROOT / "research" / "cawd_bottleneck_investigation" / "results"


def generate_native_panel(model, ae, nat_mean, nat_std, panel_items, cfg_val, device):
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
            decoded = ae.decode_for_valid_lengths(z, lat_lens)
            if decoded.shape[-1] != 67 and decoded.shape[1] == 67:
                decoded = decoded.transpose(1, 2)
            ric_b = decoded * nat_std + nat_mean
            world_b = recover_from_ric(ric_b, 22)
        for j in range(len(batch)):
            L = int(frames[j].item())
            lengths_out[bi + j] = L
            ric_out[bi + j, :L] = ric_b[j, :L].cpu().numpy()
            world_list.append(world_b[j, :L].cpu().numpy())
    return world_list, ric_out, lengths_out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    nat_mean = torch.from_numpy(np.load(DATA_ROOT / "Mean.npy")[:67].astype(np.float32)).to(device)
    nat_std = torch.from_numpy(np.load(DATA_ROOT / "Std.npy")[:67].astype(np.float32)).to(device)

    ae = AE_models["AE_Model"](input_width=67).to(device).eval()
    ae.load_state_dict(torch.load(NAT_PRE_AE_CKPT, map_location="cpu", weights_only=False)["ae"], strict=True)
    for p in ae.parameters():
        p.requires_grad_(False)

    panel_items = json.loads(PANEL_PATH.read_text())["items"][:64]
    blob = torch.load(NATIVE_S2B_CKPT, map_location="cpu", weights_only=False)
    results = {"checkpoint": str(NATIVE_S2B_CKPT), "note": "Native S2-B Scheme 2 pilot checkpoint at step 3,000 (uses pretrained native AE)", "variants": {}}

    for variant, state_key in (("raw", "mardm"), ("ema", "ema_mardm")):
        model = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="text", prediction="xstart").to(device)
        model.load_state_dict(blob[state_key], strict=False)
        model.eval()
        results["variants"][variant] = {}
        for cfg_val in (1.0, 4.5):
            print(f"\n=== Native S2-B {variant} CFG={cfg_val} ===", flush=True)
            w_list, ric_arr, lens_arr = generate_native_panel(model, ae, nat_mean, nat_std, panel_items, cfg_val, device)
            m = physical_metrics(w_list)
            results["variants"][variant][f"cfg{cfg_val}"] = m
            print(f"  S2-B {variant} CFG={cfg_val}: near_ground={m['near_ground_speed_cm_s']['mean']:.2f} cm/s, "
                  f"root_spd={m['root_speed_m_s']:.3f} m/s, whole_body={m['whole_body_speed_m_s']:.3f} m/s, "
                  f"jerk={m['foot_jerk_mean_m_s3']:.2f} m/s^3", flush=True)
            np.savez_compressed(
                OUT_DIR / f"native_s2b_{variant}_gen_cfg{cfg_val}.npz",
                ric=ric_arr, lengths=lens_arr, motion_ids=np.asarray([r["motion_id"] for r in panel_items]),
            )

    (OUT_DIR / "part2_native_s2b_comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== PART 2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
