"""Stage 1: Checkpoint-level timestep x MAR-mask diagnostic on S2-B, Corrected_P0, Corrected_J3.

Evaluates 16 held-out recorded motions with corrected P3 posterior contact sequences & geometry.
Compares: correct, shifted (+12f), shuffled, none (geometry retained, contact dropped).
Grid: t in {0, 5, 10, 20, 25, 35, 45, 49} x mask_ratio in {0.25, 0.50, 0.75, 1.00}.
"""

import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.geometry import load_support_geometry
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.foot_contact.posterior import ManuscriptContactPosterior
from train_physmard import load_generator
from utils.motion_process import recover_from_ric
from utils.train_utils import lengths_to_mask

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
PANEL_PATH = ROOT / "research" / "historical-physical-evaluation" / "dev_panel_256.json"
AE_PATH = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
S2B_PATH = Path("/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar")
P0_PATH = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P0_final_5000/checkpoint_005000.pt")
J3_PATH = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/J3/checkpoint_001000.pt")
P3_CKPT = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P3/posterior_update_64.pt")
P3_CFG = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P3/p3_corrected_config.json")
OUT_DIR = ROOT / "research" / "contact_conditioning_loss_isolation" / "results"

TIMESTEPS = (0, 5, 10, 20, 25, 35, 45, 49)
MASK_RATIOS = (0.25, 0.50, 0.75, 1.00)
LEFT_ANKLE, LEFT_TOE = 7, 10
RIGHT_ANKLE, RIGHT_TOE = 8, 11


def load_ckpt(name, device):
    if name == "S2-B":
        m = physmard_manuscript(ae_dim=512, cond_mode="text", prediction="xstart",
                                use_kl=False, contact_conditioning=True).to(device)
        m.load_state_dict(torch.load(S2B_PATH, map_location="cpu", weights_only=False)["ema_mardm"], strict=False)
    else:
        m = physmard_manuscript(ae_dim=512, cond_mode="text", prediction="xstart",
                                use_kl=False, contact_conditioning=True,
                                contact_attention_mode="aligned_local").to(device)
        load_generator(m, S2B_PATH, P0_PATH)
        if name == "Corrected_J3":
            saved = torch.load(J3_PATH, map_location="cpu", weights_only=False)
            m.load_state_dict(saved["ema_contact"], strict=False)
    return m.eval().requires_grad_(False)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    mean = torch.as_tensor(np.load(DATA_ROOT / "Mean.npy")[:67].astype(np.float32), device=device)
    std = torch.as_tensor(np.load(DATA_ROOT / "Std.npy")[:67].astype(np.float32), device=device)
    ae = AE_models["AE_Model"](input_width=67).to(device).eval()
    ae.load_state_dict(torch.load(AE_PATH, map_location="cpu", weights_only=False)["ae"], strict=True)
    ae.requires_grad_(False)
    posterior = P3PosteriorConditioner(str(P3_CKPT), str(P3_CFG), device).posterior.to(device).eval()

    items = json.loads(PANEL_PATH.read_text())["items"][:16]
    ric_list, lens_list, caps = [], [], []
    for r in items:
        arr = np.load(DATA_ROOT / "new_joint_vecs" / f"{r['motion_id']}.npy")[:, :67].astype(np.float32)
        L = (min(int(r["frames"]), len(arr)) // 4) * 4
        ric_list.append(torch.from_numpy(arr[:L]).to(device))
        lens_list.append(L)
        caps.append(r["caption"])
    max_L = max(lens_list)
    B = len(ric_list)
    lengths = torch.tensor(lens_list, device=device, dtype=torch.long)
    lat_lens = lengths // 4
    T_lat = max_L // 4
    ric_pad = torch.zeros(B, max_L, 67, device=device)
    for i, x in enumerate(ric_list):
        ric_pad[i, :lens_list[i]] = x

    with torch.no_grad():
        world_gt = recover_from_ric(ric_pad, 22)
        z_gt = ae.encode((ric_pad - mean) / std)
        if z_gt.shape[-1] != 512 and z_gt.shape[1] == 512:
            z_gt = z_gt.transpose(1, 2)  # [B, T_lat, 512]
        # Corrected P3 posterior contact states & geometry
        geom = torch.zeros(B, 12, device=device)
        geom[:, [0, 6]] = 0.05; geom[:, [1, 7]] = 0.05; geom[:, [2, 8]] = 0.12
        st_correct = torch.zeros(B, 2, max_L, dtype=torch.long, device=device)
        for side, (ai, ti) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
            for i in range(B):
                Li = lens_list[i]
                f_ll, _ = posterior.compatibility(
                    world_gt[i:i+1, :Li, ai], world_gt[i:i+1, :Li, ti],
                    geom[i:i+1, side*6:(side+1)*6], lengths[i:i+1],
                )
                st_correct[i, side, :Li] = f_ll[0].argmax(dim=-1)

    st_shifted = torch.zeros_like(st_correct)
    st_shuffled = torch.zeros_like(st_correct)
    rng = np.random.default_rng(2026)
    for i in range(B):
        L = lens_list[i]
        st_shifted[i, :, :L] = torch.roll(st_correct[i, :, :L], 12, dims=1)
        perm = torch.from_numpy(rng.permutation(L)).to(device)
        st_shuffled[i, :, :L] = st_correct[i, :, perm]

    non_pad = lengths_to_mask(lat_lens, T_lat)
    pad_mask = ~non_pad

    results = {}
    for ck in ("S2-B", "Corrected_P0", "Corrected_J3"):
        print(f"\n=== Stage 1: {ck} ===", flush=True)
        model = load_ckpt(ck, device)
        diff = model.DiffMLPs.train_diffusion
        ac = torch.as_tensor(diff.alphas_cumprod, device=device, dtype=torch.float32)
        with torch.no_grad():
            cond_vec = model.encode_text(caps)

        # Contact token representations (fixed across t and mask_ratio)
        with torch.no_grad():
            c_cor = model.contact_tokens(geom, st_correct, pad_mask)
            c_shf = model.contact_tokens(geom, st_shifted, pad_mask)
            c_shu = model.contact_tokens(geom, st_shuffled, pad_mask)
            # "none" contact: geometry retained, contact tokens zeroed (valid mask kept to avoid softmax NaN)
            c_non = (c_cor[0], torch.zeros_like(c_cor[1]), c_cor[2])

        ck_res = {}
        for mr in MASK_RATIOS:
            g_m = torch.Generator(device=device); g_m.manual_seed(100 + int(mr * 100))
            if mr >= 1.0:
                mask = non_pad.clone()
            else:
                mask = (torch.rand((B, T_lat), device=device, generator=g_m) < mr) & non_pad
                # Ensure >=1 masked token per sample
                for i in range(B):
                    if not mask[i].any():
                        mask[i, 0] = True
            z_in = torch.where(mask.unsqueeze(-1), model.mask_latent.to(device).view(1, 1, 512).expand(B, T_lat, 512), z_gt)
            with torch.no_grad():
                ctx = {
                    "correct": model.forward(z_in, cond_vec, pad_mask, force_mask=False, contact=c_cor),
                    "shifted": model.forward(z_in, cond_vec, pad_mask, force_mask=False, contact=c_shf),
                    "shuffled": model.forward(z_in, cond_vec, pad_mask, force_mask=False, contact=c_shu),
                    "none": model.forward(z_in, cond_vec, pad_mask, force_mask=False, contact=c_non),
                }
            mr_key = f"mask_{int(mr*100)}"
            ck_res[mr_key] = {}
            for t in TIMESTEPS:
                g_n = torch.Generator(device=device); g_n.manual_seed(777 + t)
                eps = torch.randn(z_gt.shape, device=device, generator=g_n)
                z_t = ac[t].sqrt() * z_gt + (1.0 - ac[t]).sqrt() * eps
                t_flat = torch.full((B * T_lat,), t, device=device, dtype=torch.long)
                zt_flat = z_t.reshape(-1, 512)
                mse = {}
                x0s = {}
                with torch.no_grad():
                    for k, c_ctx in ctx.items():
                        x0 = model.DiffMLPs.net(zt_flat, t_flat, c_ctx.reshape(-1, c_ctx.shape[-1])).reshape(B, T_lat, 512)
                        x0s[k] = x0
                        mse[k] = float(((x0[mask] - z_gt[mask]) ** 2).mean().item())
                adv_shf = mse["shifted"] - mse["correct"]
                adv_shu = mse["shuffled"] - mse["correct"]
                adv_non = mse["none"] - mse["correct"]
                ck_res[mr_key][f"t{t}"] = {
                    "mse": mse,
                    "adv_shifted_minus_correct": adv_shf,
                    "adv_shuffled_minus_correct": adv_shu,
                    "adv_none_minus_correct": adv_non,
                    "x0_l2_correct_vs_shifted": float((x0s["correct"][mask] - x0s["shifted"][mask]).norm(dim=-1).mean().item()),
                    "mar_l2_correct_vs_shifted": float((ctx["correct"][mask] - ctx["shifted"][mask]).norm(dim=-1).mean().item()),
                }
            s25 = ck_res[mr_key]["t25"]
            print(f"  {mr_key:8s} t=25 | adv(shf-cor)={s25['adv_shifted_minus_correct']:+.5f} | "
                  f"adv(shu-cor)={s25['adv_shuffled_minus_correct']:+.5f} | "
                  f"adv(non-cor)={s25['adv_none_minus_correct']:+.5f} | "
                  f"x0_d={s25['x0_l2_correct_vs_shifted']:.4f}", flush=True)
        results[ck] = ck_res
        del model
        torch.cuda.empty_cache()

    (OUT_DIR / "stage1_timestep_mask_diag.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== STAGE 1 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
