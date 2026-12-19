"""Stage 2: Gradient-level causal diagnostic at Corrected_P0 checkpoint.

Independently computes gradients for:
  - native_MSE
  - A_VLB
  - B_height
  - B_pitch
  - B_velocity
  - full_J3 (A_VLB + B_height + B_pitch + B_velocity)

Reports gradient norms and pairwise cosine similarities separately for:
  1. state_embedding
  2. ordered_state_projection
  3. contact_cross_attn.attention (Q/K/V)
  4. contact_cross_attn.output
  5. DiffMLPs (conditioning-facing denoiser)
  6. other_trainable
"""

import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.distributions import Normal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.geometry import FPS, flat_ankle_to_toe_angle, foot_frame, support_point_positions
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.foot_contact.semantics import SLIDE, STICK, classify_contact_transitions
from train_physmard import load_generator
from utils.motion_process import recover_from_ric
from utils.train_utils import cosine_schedule, lengths_to_mask

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
PANEL_PATH = ROOT / "research" / "historical-physical-evaluation" / "dev_panel_256.json"
AE_PATH = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
S2B_PATH = Path("/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar")
P0_PATH = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P0_final_5000/checkpoint_005000.pt")
P3_CKPT = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P3/posterior_update_64.pt")
P3_CFG = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P3/p3_corrected_config.json")
OUT_DIR = ROOT / "research" / "contact_conditioning_loss_isolation" / "results"

LEFT_ANKLE, LEFT_TOE = 7, 10
RIGHT_ANKLE, RIGHT_TOE = 8, 11


def param_group_of(name: str) -> str:
    if "state_embedding" in name:
        return "state_embedding"
    if "ordered_state_projection" in name:
        return "ordered_state_projection"
    if "contact_cross_attn.attention" in name:
        return "contact_cross_attn_qkv"
    if "contact_cross_attn.output" in name:
        return "contact_cross_attn_out"
    if name.startswith("DiffMLPs."):
        return "DiffMLPs"
    return "other_trainable"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(3407)

    mean = torch.as_tensor(np.load(DATA_ROOT / "Mean.npy")[:67].astype(np.float32), device=device)
    std = torch.as_tensor(np.load(DATA_ROOT / "Std.npy")[:67].astype(np.float32), device=device)
    ae = AE_models["AE_Model"](input_width=67).to(device).eval().requires_grad_(False)
    ae.load_state_dict(torch.load(AE_PATH, map_location="cpu", weights_only=False)["ae"], strict=True)
    posterior = P3PosteriorConditioner(str(P3_CKPT), str(P3_CFG), device).posterior.to(device).eval().requires_grad_(False)

    model = physmard_manuscript(
        ae_dim=512, cond_mode="text", prediction="xstart",
        use_kl=False, contact_conditioning=True, contact_attention_mode="aligned_local",
    ).to(device)
    load_generator(model, S2B_PATH, P0_PATH)
    model.train()
    # Freeze clip_model
    for n, p in model.named_parameters():
        p.requires_grad_(not n.startswith("clip_model."))

    items = json.loads(PANEL_PATH.read_text())["items"][:8]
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
        w_gt = recover_from_ric(ric_pad, 22)
        z_gt = ae.encode((ric_pad - mean) / std)
        if z_gt.shape[-1] != 512 and z_gt.shape[1] == 512:
            z_gt = z_gt.transpose(1, 2)
        geom = torch.zeros(B, 12, device=device)
        geom[:, [0, 6]] = 0.05; geom[:, [1, 7]] = 0.05; geom[:, [2, 8]] = 0.12
        st = torch.zeros(B, 2, max_L, dtype=torch.long, device=device)
        for side, (ai, ti) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
            for i in range(B):
                Li = lens_list[i]
                f_ll, _ = posterior.compatibility(w_gt[i:i+1, :Li, ai], w_gt[i:i+1, :Li, ti], geom[i:i+1, side*6:(side+1)*6], lengths[i:i+1])
                st[i, side, :Li] = f_ll[0].argmax(dim=-1)

    non_pad = lengths_to_mask(lat_lens, T_lat)
    pad_mask = ~non_pad
    mask = (torch.rand((B, T_lat), device=device) < 0.5) & non_pad
    for i in range(B):
        if not mask[i].any():
            mask[i, 0] = True
    z_in = torch.where(mask.unsqueeze(-1), model.mask_latent.to(device).view(1, 1, 512).expand(B, T_lat, 512), z_gt)
    cond_vec = model.encode_text(caps)
    contact = model.contact_tokens(geom, st, pad_mask)
    z_ctx = model.forward(z_in, cond_vec, pad_mask, force_mask=False, contact=contact)

    # Fixed timestep & noise for matched gradient comparison
    diff = model.DiffMLPs.train_diffusion
    ac = torch.as_tensor(diff.alphas_cumprod, device=device, dtype=torch.float32)
    t_idx = torch.full((B,), 15, device=device, dtype=torch.long)
    noise = torch.randn_like(z_gt)
    a_t = ac[t_idx].view(B, 1, 1)
    z_t = a_t.sqrt() * z_gt + (1.0 - a_t).sqrt() * noise
    t_flat = t_idx.unsqueeze(1).expand(B, T_lat).reshape(-1)
    x0_hat = model.DiffMLPs.net(z_t.reshape(-1, 512), t_flat, z_ctx.reshape(-1, z_ctx.shape[-1])).reshape(B, T_lat, 512)

    # 1. Native MSE
    loss_mse = ((x0_hat[mask] - z_gt[mask]) ** 2).mean()

    # 2. A_VLB
    seq_ids = torch.arange(B, device=device)[:, None].expand(B, T_lat).reshape(-1)[mask.reshape(-1)]
    loss_vlb = model.DiffMLPs.nelbo_loss(z_gt[mask], z_ctx[mask], seq_ids, B, 1)
    if isinstance(loss_vlb, tuple):
        loss_vlb = loss_vlb[0]

    # 3. Physical components (height, pitch, velocity) from EXACT SAME x0_hat
    z_seq = torch.where(mask.unsqueeze(-1), x0_hat, z_gt)
    dec = model.decoder_time_major(ae.decode(z_seq.transpose(1, 2)))
    w_pred = recover_from_ric(dec * std + mean, 22)
    sc = posterior.scales()
    sup_ids = torch.tensor([1, 1, 1, 1, 1, 2, 2], device=device)
    tmat = classify_contact_transitions(torch.arange(7, device=device)[:, None], torch.arange(7, device=device)[None, :])

    lh, lp, lv = w_pred.new_tensor(0.0), w_pred.new_tensor(0.0), w_pred.new_tensor(0.0)
    for side, (ai, ti) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
        for i in range(B):
            Li = lens_list[i]
            ank = w_pred[i:i+1, :Li, ai]
            toe = w_pred[i:i+1, :Li, ti]
            g = geom[i:i+1, side*6:(side+1)*6]
            s = st[i, side, :Li]
            pts = support_point_positions(ank, toe, g)[0]  # [Li, 3, 3]
            _, _, _, pitch = foot_frame(ank, toe)
            pitch = pitch[0, :, 0]
            h = pts[torch.arange(Li, device=device), sup_ids[s], 1]
            h_mu = torch.where(s == 0, sc["air_height_mean"], torch.zeros_like(h))
            h_sd = torch.where(s == 0, sc["air_height_sd"], sc["contact_height_sd"])
            lh = lh - Normal(h_mu, h_sd).log_prob(h).mean()
            flat = (s == 1) | (s == 2)
            p_mu = torch.where(flat, flat_ankle_to_toe_angle(g)[0].expand(Li), sc["other_pitch_mean"].expand(Li))
            p_sd = torch.where(flat, sc["flat_pitch_sd"], sc["other_pitch_sd"])
            lp = lp - Normal(p_mu, p_sd).log_prob(pitch).mean()
            sp_e = sup_ids[s[1:]]
            v = (pts[1:, :, [0, 2]] - pts[:-1, :, [0, 2]])[torch.arange(Li - 1, device=device), sp_e] * FPS
            tc = tmat[s[:-1], s[1:]]
            vsd = torch.where(tc == STICK, sc["stick_speed_sd"], torch.where(tc == SLIDE, sc["slide_speed_sd"], sc["free_speed_sd"]))
            lv = lv - Normal(0.0, vsd[:, None]).log_prob(v).sum(-1).mean()
    lh /= (2 * B); lp /= (2 * B); lv /= (2 * B)
    l_j3 = loss_vlb + lh + lp + lv

    losses = {
        "native_MSE": loss_mse,
        "A_VLB": loss_vlb,
        "B_height": lh,
        "B_pitch": lp,
        "B_velocity": lv,
        "full_J3": l_j3,
    }

    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = sorted(set(param_group_of(n) for n, _ in named_params))
    grads = {}
    norms = {g: {} for g in groups}

    for lname, lval in losses.items():
        model.zero_grad(set_to_none=True)
        gs = torch.autograd.grad(lval, [p for _, p in named_params], retain_graph=True, allow_unused=True)
        g_by_grp = {g: [] for g in groups}
        for (n, p), gv in zip(named_params, gs):
            gname = param_group_of(n)
            t = gv.detach().reshape(-1) if gv is not None else torch.zeros(p.numel(), device=device)
            g_by_grp[gname].append(t)
        grads[lname] = {g: torch.cat(vs) for g, vs in g_by_grp.items()}
        for g in groups:
            norms[g][lname] = float(grads[lname][g].norm().item())

    cosines = {}
    lnames = list(losses.keys())
    for g in groups:
        cosines[g] = {}
        for i, a in enumerate(lnames):
            for b in lnames[i+1:]:
                va, vb = grads[a][g], grads[b][g]
                na, nb = va.norm().item(), vb.norm().item()
                c = float((va @ vb).item() / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0
                cosines[g][f"{a} vs {b}"] = c

    out = {"loss_values": {k: float(v.item()) for k, v in losses.items()}, "group_grad_norms": norms, "group_cosines": cosines}
    (OUT_DIR / "stage2_grad_diag.json").write_text(json.dumps(out, indent=2) + "\n")
    print("=== STAGE 2 GRADIENT DIAGNOSTIC COMPLETE ===", flush=True)
    for g in groups:
        print(f"  [{g:24s}] MSE={norms[g]['native_MSE']:.4f} | VLB={norms[g]['A_VLB']:.1f} | "
              f"H={norms[g]['B_height']:.4f} | P={norms[g]['B_pitch']:.4f} | V={norms[g]['B_velocity']:.4f} | "
              f"cos(VLB,V)={cosines[g]['A_VLB vs B_velocity']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
