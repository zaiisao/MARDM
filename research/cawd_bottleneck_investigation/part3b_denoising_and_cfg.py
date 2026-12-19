"""Part 3b: Controlled denoising (single vs multi-token) and CFG geometry/sweep for Native S2-B raw vs CAWD-MARDM raw (step 3000)."""

import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.MARDM import MARDM_models
from utils.motion_process import recover_from_ric
from utils.cawd_adapter import CAWDAdapter
from research.cawd_mardm_baseline.train_cawd_mardm import physical_metrics

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
NAT_PRE_AE_CKPT = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
CAWD_AE_CKPT = Path("/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt")
CAWD_STATS_PATH = ROOT / "research" / "cawd_ae" / "results" / "cawd_stats.npz"
NATIVE_S2B_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar")
CAWD_MARDM_CKPT = Path("/disk4/jaehoon/cawd_mardm_baseline_20261219/cawd_mardm_step003000.pt")
PANEL_PATH = ROOT / "research" / "historical-physical-evaluation" / "dev_panel_256.json"
OUT_DIR = ROOT / "research" / "cawd_bottleneck_investigation" / "results"


def load_val_motions(panel_items, device):
    ric_list, lens_list, caps = [], [], []
    for r in panel_items:
        arr = np.load(DATA_ROOT / "new_joint_vecs" / f"{r['motion_id']}.npy")[:, :67].astype(np.float32)
        L = min(int(r["frames"]), len(arr))
        L = (L // 4) * 4
        ric_list.append(torch.from_numpy(arr[:L]).to(device))
        lens_list.append(L)
        caps.append(r["caption"])
    return ric_list, lens_list, caps


def pad_encode(ric_list, lens_list, ae, norm_fn, device):
    max_L = max(lens_list)
    B = len(ric_list)
    x = torch.zeros(B, max_L, 67, device=device)
    for i, r in enumerate(ric_list):
        x[i, : lens_list[i]] = norm_fn(r, lens_list[i])
    with torch.inference_mode():
        z = ae.encode(x)
    # ensure [B, T_lat, D]
    if z.shape[1] == 512 and z.shape[2] != 512:
        z = z.transpose(1, 2)
    lat_lens = torch.tensor([L // 4 for L in lens_list], device=device, dtype=torch.long)
    return z, lat_lens


def decode_world(z, lat_lens, lens_list, ae, denorm_world_fn):
    if z.shape[-1] == 512 and z.shape[1] != 512:
        z = z.transpose(1, 2)
    with torch.inference_mode():
        dec = ae.decode_for_valid_lengths(z, lat_lens)
        if dec.shape[-1] != 67 and dec.shape[1] == 67:
            dec = dec.transpose(1, 2)
        worlds = []
        for i, L in enumerate(lens_list):
            worlds.append(denorm_world_fn(dec[i, :L], L).cpu().numpy())
    return worlds


def get_context_cond(model, z_gt, lat_lens, caps, mask_bool, device):
    """Run forward_transformer with mask_bool (True = masked)."""
    B, T, D = z_gt.shape
    cond_vec = model.encode_text(caps)
    pad_mask = torch.arange(T, device=device).unsqueeze(0) >= lat_lens.unsqueeze(1)
    # token_conds from transformer
    z_in = z_gt.clone()
    # Replace masked tokens with mask_token
    if hasattr(model, "mask_token"):
        mt = model.mask_token.to(device).view(1, 1, -1)
        z_in = torch.where(mask_bool.unsqueeze(-1), mt.expand(B, T, D), z_in)
    x = model.input_process(z_in.permute(1, 0, 2))  # [T, B, H]
    # Use model.forward_transformer directly if available
    if hasattr(model, "forward_transformer"):
        cond_full = model.forward_transformer(x, cond_vec, mask_bool, pad_mask)
        return cond_full, cond_vec, pad_mask
    return None, cond_vec, pad_mask


def predict_x0_from_diff(model, z_gt, z_t, t_idx, cond_tokens, cond_uncond_tokens=None):
    """Single-step x0 prediction from model.diffmlps."""
    B, T, D = z_gt.shape
    t_flat = torch.full((B * T,), int(t_idx), device=z_gt.device, dtype=torch.long)
    zt_flat = z_t.reshape(B * T, D)
    c_flat = cond_tokens.reshape(B * T, -1)
    with torch.inference_mode():
        pred = model.DiffMLPs.net(zt_flat, t_flat, c_flat)
        x0_hat = pred.reshape(B, T, D)
    return x0_hat


def run_cfg_sweep(model, ae, denorm_world_fn, caps, lens_list, device, cfg_vals=(1.0, 2.0, 3.0, 4.5, 6.0)):
    lat_lens = torch.tensor([L // 4 for L in lens_list], device=device, dtype=torch.long)
    res = {}
    for cfg in cfg_vals:
        random.seed(123); np.random.seed(123); torch.manual_seed(123); torch.cuda.manual_seed_all(123)
        with torch.inference_mode():
            z = model.generate(caps, lat_lens, timesteps=18, cond_scale=cfg, temperature=1.0)
        worlds = decode_world(z, lat_lens, lens_list, ae, denorm_world_fn)
        m = physical_metrics(worlds)
        res[f"cfg{cfg}"] = {
            "near_ground_cm_s": m["near_ground_speed_cm_s"]["mean"],
            "root_speed_m_s": m["root_speed_m_s"],
            "whole_body_speed_m_s": m["whole_body_speed_m_s"],
            "foot_jerk_m_s3": m["foot_jerk_mean_m_s3"],
            "cancellation_ratio": m["root_vs_rel_coordination"]["cancellation_ratio"],
        }
        print(f"    CFG={cfg}: ng={res[f'cfg{cfg}']['near_ground_cm_s']:.2f} cm/s, "
              f"root={res[f'cfg{cfg}']['root_speed_m_s']:.3f}, wb={res[f'cfg{cfg}']['whole_body_speed_m_s']:.3f}, "
              f"jerk={res[f'cfg{cfg}']['foot_jerk_m_s3']:.1f}", flush=True)
    return res


def run_denoising_and_cfg_geom(model, z_gt, lat_lens, caps, ae, denorm_world_fn, lens_list, device, label):
    """Run controlled denoising at t in [100, 500, 900] (single-token vs multi-token) and CFG geometry at t=500."""
    B, T, D = z_gt.shape
    # Empirical per-dim variance of valid tokens
    valid = torch.arange(T, device=device).unsqueeze(0) < lat_lens.unsqueeze(1)
    z_valid = z_gt[valid]
    z_var = z_valid.var(dim=0).clamp_min(1e-6)

    # GT world positions
    gt_worlds = decode_world(z_gt, lat_lens, lens_list, ae, denorm_world_fn)

    # Noise schedule from model.DiffMLPs
    alphas_cumprod = model.DiffMLPs.train_diffusion.alphas_cumprod if hasattr(model.DiffMLPs, "train_diffusion") else model.DiffMLPs.diffusion.alphas_cumprod
    if isinstance(alphas_cumprod, np.ndarray):
        alphas_cumprod = torch.from_numpy(alphas_cumprod).float().to(device)
    else:
        alphas_cumprod = alphas_cumprod.to(device).float()

    def eval_mode(mode_name, mask_bool, t_val):
        torch.manual_seed(777)
        eps = torch.randn_like(z_gt)
        ac = alphas_cumprod[t_val]
        z_t = ac.sqrt() * z_gt + (1.0 - ac).sqrt() * eps

        # Forward through model's transformer conditioning
        cond_vec = model.encode_text(caps)
        pad_mask = ~valid
        # Get conditioned tokens via model.cond_emb / transformer
        try:
            with torch.inference_mode():
                c_cond = model.forward_cond(z_gt, mask_bool, pad_mask, cond_vec) if hasattr(model, "forward_cond") else None
                if c_cond is None:
                    # Fallback: use raw text cond repeated
                    c_cond = model.cond_emb(cond_vec).unsqueeze(1).expand(B, T, -1)
        except Exception:
            c_cond = None
        if c_cond is None:
            return {"error": "could not build transformer conditioning"}

        x0_hat = predict_x0_from_diff(model, z_gt, z_t, t_val, c_cond)
        sel = mask_bool & valid
        diff = x0_hat[sel] - z_gt[sel]
        mse = float((diff ** 2).mean().item())
        var_norm_mse = float(((diff ** 2) / z_var.unsqueeze(0)).mean().item())

        # Replace masked tokens with x0_hat for decoded metrics
        z_out = torch.where(sel.unsqueeze(-1), x0_hat, z_gt)
        w_out = decode_world(z_out, lat_lens, lens_list, ae, denorm_world_fn)
        pos_errs = [float(np.sqrt(((a - b) ** 2).sum(axis=-1)).mean()) for a, b in zip(w_out, gt_worlds)]
        vel_errs = [float(np.sqrt(((np.diff(a, axis=0) - np.diff(b, axis=0)) ** 2).sum(axis=-1)).mean() * 20.0) for a, b in zip(w_out, gt_worlds)]
        m = physical_metrics(w_out)
        return {
            "n_tokens": int(sel.sum().item()),
            "latent_mse": mse,
            "var_norm_latent_mse": var_norm_mse,
            "world_pos_rmse_m": float(np.mean(pos_errs)),
            "world_vel_rmse_m_s": float(np.mean(vel_errs)),
            "near_ground_cm_s": m["near_ground_speed_cm_s"]["mean"],
            "root_speed_m_s": m["root_speed_m_s"],
            "foot_jerk_m_s3": m["foot_jerk_mean_m_s3"],
            "cancellation_ratio": m["root_vs_rel_coordination"]["cancellation_ratio"],
        }

    # Masks
    single_mask = torch.zeros_like(valid)
    for i in range(B):
        mid = int(lat_lens[i].item()) // 2
        single_mask[i, mid] = True
    multi_mask = valid.clone()

    out = {"denoising": {}, "cfg_geometry_t500": {}}
    for t_val in (5, 25, 45):
        out["denoising"][f"single_t{t_val}"] = eval_mode("single", single_mask, t_val)
        out["denoising"][f"multi_t{t_val}"] = eval_mode("multi", multi_mask, t_val)

    # CFG geometry at t=25 (multi-token)
    try:
        torch.manual_seed(777)
        eps = torch.randn_like(z_gt)
        ac = alphas_cumprod[25]
        z_t = ac.sqrt() * z_gt + (1.0 - ac).sqrt() * eps
        with torch.inference_mode():
            cond_vec = model.encode_text(caps)
            uncond_vec = torch.zeros_like(cond_vec)
            c_cond = model.cond_emb(cond_vec).unsqueeze(1).expand(B, T, -1)
            c_uncond = model.cond_emb(uncond_vec).unsqueeze(1).expand(B, T, -1)
        x0_c = predict_x0_from_diff(model, z_gt, z_t, 25, c_cond)[valid]
        x0_u = predict_x0_from_diff(model, z_gt, z_t, 25, c_uncond)[valid]
        g = x0_c - x0_u
        target = z_gt[valid] - x0_u
        ratio = float((g.norm(dim=-1) / x0_u.norm(dim=-1).clamp_min(1e-6)).mean().item())
        cos_gt = float(F.cosine_similarity(g, target, dim=-1).mean().item())
        out["cfg_geometry_t25"] = {"guidance_over_uncond_norm_ratio": ratio, "cos_guidance_vs_gt_dir": cos_gt}
    except Exception as e:
        out["cfg_geometry_t25"] = {"error": str(e)}

    print(f"  [{label}] denoising single_t25={out['denoising']['single_t25'].get('var_norm_latent_mse', 'ERR')}, "
          f"multi_t25={out['denoising']['multi_t25'].get('var_norm_latent_mse', 'ERR')}, "
          f"cfg_geom={out['cfg_geometry_t25']}", flush=True)
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    panel_items = json.loads(PANEL_PATH.read_text())["items"][:16]
    ric_list, lens_list, caps = load_val_motions(panel_items, device)

    nat_mean = torch.from_numpy(np.load(DATA_ROOT / "Mean.npy")[:67].astype(np.float32)).to(device)
    nat_std = torch.from_numpy(np.load(DATA_ROOT / "Std.npy")[:67].astype(np.float32)).to(device)
    nat_ae = AE_models["AE_Model"](input_width=67).to(device).eval()
    nat_ae.load_state_dict(torch.load(NAT_PRE_AE_CKPT, map_location="cpu", weights_only=False)["ae"], strict=True)

    cawd_ae = AE_models["AE_Model"](input_width=67).to(device).eval()
    cawd_ae.load_state_dict(torch.load(CAWD_AE_CKPT, map_location="cpu", weights_only=False)["ae"], strict=True)
    adapter = CAWDAdapter(CAWD_STATS_PATH).to(device)

    results = {}

    # Native S2-B raw
    print("=== Native S2-B raw ===", flush=True)
    nat_model = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="text", prediction="xstart").to(device).eval()
    nat_model.load_state_dict(torch.load(NATIVE_S2B_CKPT, map_location="cpu", weights_only=False)["mardm"], strict=False)
    z_nat, ll_nat = pad_encode(ric_list, lens_list, nat_ae, lambda r, L: (r - nat_mean) / nat_std, device)
    nat_denorm = lambda d, L: recover_from_ric((d * nat_std + nat_mean).unsqueeze(0), 22)[0]
    results["native_s2b_raw"] = run_denoising_and_cfg_geom(nat_model, z_nat, ll_nat, caps, nat_ae, nat_denorm, lens_list, device, "native_s2b_raw")
    results["native_s2b_raw"]["cfg_sweep_16"] = run_cfg_sweep(nat_model, nat_ae, nat_denorm, caps, lens_list, device)

    # CAWD-MARDM raw
    print("\n=== CAWD-MARDM raw ===", flush=True)
    cawd_model = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="text", prediction="xstart").to(device).eval()
    cawd_model.load_state_dict(torch.load(CAWD_MARDM_CKPT, map_location="cpu", weights_only=False)["mardm"], strict=False)
    z_cawd, ll_cawd = pad_encode(ric_list, lens_list, cawd_ae, lambda r, L: adapter.encode_ric_to_cawd_norm(r.unsqueeze(0), torch.tensor([L], device=device))[0], device)
    cawd_denorm = lambda d, L: adapter.decode_cawd_norm_to_world_joints(d.unsqueeze(0), torch.tensor([L], device=device))[0]
    results["cawd_mardm_raw"] = run_denoising_and_cfg_geom(cawd_model, z_cawd, ll_cawd, caps, cawd_ae, cawd_denorm, lens_list, device, "cawd_mardm_raw")
    results["cawd_mardm_raw"]["cfg_sweep_16"] = run_cfg_sweep(cawd_model, cawd_ae, cawd_denorm, caps, lens_list, device)

    (OUT_DIR / "part3b_denoising_and_cfg.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== PART 3B COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
