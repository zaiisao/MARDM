"""Stage 3: Controlled 6-arm contact-conditioning loss isolation ablation.

All arms initialize from exact Corrected_P0 (P0_final_5000/checkpoint_005000.pt)
and freeze the corrected P3 posterior & prior.

  Arm A: Native MSE | Demanding 25% | No physics
  Arm B: Native MSE | Demanding 0%  | No physics
  Arm C: VLB        | Demanding 0%  | No physics
  Arm D: VLB        | Demanding 0%  | Full J3 physics (H + P + V)
  Arm E: VLB        | Demanding 25% | No physics
  Arm F: VLB        | Demanding 25% | Full J3 physics (H + P + V)

Each arm runs 1,000 updates (seed=3407, batch_size=32, lr=5e-5, EMA=0.999, clip=1.0),
saving checkpoints to /disk4/jaehoon/loss_isolation_20261219/arm_{ARM}/step_{0100,0300,0500,1000}.pt.
"""

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Normal
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.geometry import FPS, flat_ankle_to_toe_angle, foot_frame, support_point_positions
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.foot_contact.semantics import SLIDE, STICK, classify_contact_transitions
from train_physmard import load_generator
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric
from utils.train_utils import cosine_schedule, get_mask_subset_prob, lengths_to_mask, update_ema

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
AE_PATH = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
S2B_PATH = Path("/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar")
P0_PATH = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P0_final_5000/checkpoint_005000.pt")
P3_CKPT = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P3/posterior_update_64.pt")
P3_CFG = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P3/p3_corrected_config.json")
CKPT_BASE = Path("/disk3/jaehoon/loss_isolation_20261219")
OUT_DIR = ROOT / "research" / "contact_conditioning_loss_isolation" / "results"

ARMS = {
    "A": {"recon": "mse", "demand_prob": 0.25, "physics": False},
    "B": {"recon": "mse", "demand_prob": 0.00, "physics": False},
    "C": {"recon": "vlb", "demand_prob": 0.00, "physics": False},
    "D": {"recon": "vlb", "demand_prob": 0.00, "physics": True},
    "E": {"recon": "vlb", "demand_prob": 0.25, "physics": False},
    "F": {"recon": "vlb", "demand_prob": 0.25, "physics": True},
}

SEED = 3407
BATCH_SIZE = 32
N_UPDATES = 1000
LR = 5e-5
SAVE_STEPS = (1000,)
LEFT_ANKLE, LEFT_TOE = 7, 10
RIGHT_ANKLE, RIGHT_TOE = 8, 11


def sample_mask(lat_lens, max_l, non_pad, demand_prob, device):
    B = len(lat_lens)
    rand_time = cosine_schedule(torch.rand((B,), device=device))
    num_tokens = torch.clamp(torch.ceil(rand_time * lat_lens.float()).long(), min=1)
    scores = torch.rand((B, max_l), device=device).masked_fill(~non_pad, 1e9)
    order = scores.argsort(dim=1)
    ranks = order.argsort(dim=1)
    mask = (ranks < num_tokens[:, None]) & non_pad
    demanding = None
    if demand_prob > 0.0:
        demanding = torch.rand((B,), device=device) < demand_prob
        mask = torch.where(demanding[:, None], non_pad, mask)
    return mask, demanding


def compute_physics_nll(posterior, w_pred, st, geom, lens_list, device):
    sc = posterior.scales()
    sup_ids = torch.tensor([1, 1, 1, 1, 1, 2, 2], device=device)
    tmat = classify_contact_transitions(torch.arange(7, device=device)[:, None], torch.arange(7, device=device)[None, :])
    B = len(lens_list)
    lh, lp, lv = w_pred.new_tensor(0.0), w_pred.new_tensor(0.0), w_pred.new_tensor(0.0)
    for side, (ai, ti) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
        for i in range(B):
            Li = min(lens_list[i], w_pred.shape[1])
            if Li < 2:
                continue
            ank = w_pred[i:i+1, :Li, ai]
            toe = w_pred[i:i+1, :Li, ti]
            g = geom[i:i+1, side*6:(side+1)*6]
            s = st[i, side, :Li]
            pts = support_point_positions(ank, toe, g)[0]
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
    denom = max(2 * B, 1)
    return lh / denom, lp / denom, lv / denom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS.keys()), required=True)
    ap.add_argument("--steps", type=int, default=N_UPDATES)
    args = ap.parse_args()
    cfg = ARMS[args.arm]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = CKPT_BASE / f"arm_{args.arm}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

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
    for n, p in model.named_parameters():
        p.requires_grad_(not n.startswith("clip_model."))
    ema_model = copy.deepcopy(model).eval()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0, betas=(0.9, 0.99))

    train_ds = Text2MotionDataset(
        np.zeros(67, np.float32), np.ones(67, np.float32),
        str(DATA_ROOT / "train.txt"), "t2m",
        str(DATA_ROOT / "new_joint_vecs"), str(DATA_ROOT / "texts"),
        unit_length=4, max_motion_length=196, max_text_length=20, evaluation=False,
    )
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, drop_last=True, num_workers=4, shuffle=True)
    it = iter(loader)

    diff = model.DiffMLPs.train_diffusion
    ac = torch.as_tensor(diff.alphas_cumprod, device=device, dtype=torch.float32)
    n_t = len(ac)

    log = []
    t0 = time.time()
    print(f"=== Arm {args.arm} | {cfg} | {args.steps} updates ===", flush=True)

    for step in range(1, args.steps + 1):
        try:
            captions, ric_raw, m_lens = next(it)
        except StopIteration:
            it = iter(loader)
            captions, ric_raw, m_lens = next(it)

        ric_raw = ric_raw[:, :, :67].float().to(device)
        m_lens = m_lens.long().to(device)
        lat_lens = m_lens // 4
        B = ric_raw.shape[0]
        lens_list = [int(x) for x in m_lens.tolist()]

        with torch.no_grad():
            w_gt = recover_from_ric(ric_raw, 22)
            z_gt = ae.encode((ric_raw - mean) / std)
            if z_gt.shape[-1] != 512 and z_gt.shape[1] == 512:
                z_gt = z_gt.transpose(1, 2)  # [B, T_lat, 512]
            T_lat = z_gt.shape[1]
            geom = torch.zeros(B, 12, device=device)
            geom[:, [0, 6]] = 0.05; geom[:, [1, 7]] = 0.05; geom[:, [2, 8]] = 0.12
            st = torch.zeros(B, 2, ric_raw.shape[1], dtype=torch.long, device=device)
            for side, (ai, ti) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
                for i in range(B):
                    Li = lens_list[i]
                    f_ll, _ = posterior.compatibility(w_gt[i:i+1, :Li, ai], w_gt[i:i+1, :Li, ti], geom[i:i+1, side*6:(side+1)*6], m_lens[i:i+1])
                    st[i, side, :Li] = f_ll[0].argmax(dim=-1)

        model.train()
        opt.zero_grad(set_to_none=True)

        non_pad = lengths_to_mask(lat_lens, T_lat)
        pad_mask = ~non_pad
        mask, demanding = sample_mask(lat_lens, T_lat, non_pad, cfg["demand_prob"], device)
        z_in = z_gt.clone()
        mask_r = get_mask_subset_prob(mask, 0.1)
        if demanding is not None:
            mask_r &= ~demanding[:, None]
        z_in = torch.where(mask_r.unsqueeze(-1), torch.randn_like(z_in), z_in)
        mask_m = get_mask_subset_prob(mask & ~mask_r, 0.88)
        if demanding is not None:
            mask_m |= demanding[:, None] & non_pad
        z_in = torch.where(mask_m.unsqueeze(-1), model.mask_latent.to(device).view(1, 1, 512).expand(B, T_lat, 512), z_in)

        cond_vec = model.encode_text(list(captions))
        contact = model.contact_tokens(geom, st[:, :, :T_lat * 4], pad_mask)
        z_ctx = model.forward(z_in, cond_vec, pad_mask, force_mask=False, contact=contact)

        if cfg["recon"] == "mse":
            # Native MSE with optional demanding timestep bias (t in [n_t//2, n_t) for demanding examples)
            ord_t = torch.randint(0, n_t, (B, T_lat), device=device)
            if demanding is not None:
                dem_t = torch.randint(n_t // 2, n_t, (B, T_lat), device=device)
                tok_t = torch.where(demanding[:, None], dem_t, ord_t)
            else:
                tok_t = ord_t
            t_sel = tok_t[mask]
            a_t = ac[t_sel].unsqueeze(-1)
            z_t = a_t.sqrt() * z_gt[mask] + (1.0 - a_t).sqrt() * torch.randn_like(z_gt[mask])
            x0_hat = model.DiffMLPs.net(z_t, t_sel, z_ctx[mask])
            loss_recon = ((x0_hat - z_gt[mask]) ** 2).mean()
        else:
            # Exact VLB objective (NELBO) supporting demanding examples via same context z_ctx
            seq_ids = torch.arange(B, device=device)[:, None].expand(B, T_lat).reshape(-1)[mask.reshape(-1)]
            vlb_out = model.DiffMLPs.nelbo_loss(z_gt[mask], z_ctx[mask], seq_ids, B, 1)
            loss_recon = vlb_out[0] if isinstance(vlb_out, tuple) else vlb_out

        lh = lp = lv = z_gt.new_tensor(0.0)
        if cfg["physics"]:
            sub_B = min(8, B)
            t_sub = torch.randint(0, n_t, (sub_B,), device=device)
            a_sub = ac[t_sub].view(sub_B, 1, 1)
            zt_sub = a_sub.sqrt() * z_gt[:sub_B] + (1.0 - a_sub).sqrt() * torch.randn_like(z_gt[:sub_B])
            tf = t_sub.unsqueeze(1).expand(sub_B, T_lat).reshape(-1)
            x0_sub = model.DiffMLPs.net(zt_sub.reshape(-1, 512), tf, z_ctx[:sub_B].reshape(-1, z_ctx.shape[-1])).reshape(sub_B, T_lat, 512)
            z_seq = torch.where(mask[:sub_B].unsqueeze(-1), x0_sub, z_gt[:sub_B])
            dec = model.decoder_time_major(ae.decode(z_seq.transpose(1, 2)))
            w_pred = recover_from_ric(dec * std + mean, 22)
            lh, lp, lv = compute_physics_nll(posterior, w_pred, st[:sub_B], geom[:sub_B], lens_list[:sub_B], device)

        loss = loss_recon + lh + lp + lv
        if not torch.isfinite(loss):
            print(f"[WARN] non-finite at step {step}", flush=True)
            continue
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0).item())
        opt.step()
        update_ema(model, ema_model, 0.999)

        if step % 100 == 0 or step == 1:
            rec = {
                "step": step, "recon": float(loss_recon.item()),
                "h_nll": float(lh.item()), "p_nll": float(lp.item()), "v_nll": float(lv.item()),
                "grad_norm": gnorm, "elapsed_s": time.time() - t0,
            }
            log.append(rec)
            print(f"[Arm {args.arm}] {step:4d}/{args.steps} | recon={rec['recon']:8.4f} | "
                  f"h={rec['h_nll']:.3f} p={rec['p_nll']:.3f} v={rec['v_nll']:.3f} | gn={gnorm:.2f}", flush=True)

        if step in SAVE_STEPS or step == args.steps:
            slim = {k: v.detach().cpu() for k, v in ema_model.state_dict().items() if not k.startswith("clip_model.")}
            torch.save({"ema_no_clip": slim, "step": step, "arm": args.arm}, ckpt_dir / f"step_{step:04d}.pt")

    (OUT_DIR / f"train_log_arm_{args.arm}.json").write_text(json.dumps(log, indent=2) + "\n")

    # Inline fast walking evaluation (manual, shifted, shuffled, uncond @ CFG=1.0, 16 matched seeds)
    T_F, L_T, NS = 100, 25, 16
    man_st = np.zeros((2, T_F), dtype=np.int64)
    for t in range(T_F):
        for side, off in ((0, 0), (1, 12)):
            ph = (t + off) % 24
            man_st[side, t] = 1 if ph < 12 else (5 if ph < 14 else 0)
    shf_st = np.roll(man_st, 12, axis=1)
    rng = np.random.default_rng(2026)
    shu_st = man_st[:, rng.permutation(T_F)]
    geom_2 = torch.zeros(2, 6, device=device)
    geom_2[:, 0] = 0.05; geom_2[:, 1] = 0.05; geom_2[:, 2] = 0.12
    geom_b = geom_2.reshape(1, 12).expand(NS, 12).contiguous()
    tmat = classify_contact_transitions(torch.arange(7)[:, None], torch.arange(7)[None, :]).numpy()
    sup_ids = [1, 1, 1, 1, 1, 2, 2]
    eval_out = {}
    lat_ref = w_ref = None
    for aname, st_np in (("uncond", None), ("manual", man_st), ("shifted", shf_st), ("shuffled", shu_st)):
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
        ll = torch.full((NS,), L_T, device=device, dtype=torch.long)
        g_in = None if st_np is None else geom_b
        s_in = None if st_np is None else torch.from_numpy(st_np).to(device).unsqueeze(0).expand(NS, 2, T_F).contiguous()
        with torch.inference_mode():
            z = ema_model.generate(["A person walks forward."] * NS, ll, timesteps=18, cond_scale=1.0, temperature=1.0,
                                   geometry=g_in, contact_states=s_in)
            dec = ema_model.decoder_time_major(ae.decode(z)).float()
            w = recover_from_ric(dec * std + mean, 22)
        if lat_ref is None:
            lat_ref, w_ref = z.clone(), w.clone()
        w_np = w.cpu().numpy()
        stick_v, gstick_v, root_spds, wb_spds = [], [], [], []
        g_ok, g_tot = 0, 0
        for i in range(NS):
            dv = np.diff(w_np[i], axis=0) * FPS
            root_spds.append(float(np.linalg.norm(dv[:, 0, [0, 2]], axis=-1).mean()))
            wb_spds.append(float(np.linalg.norm(dv, axis=-1).mean()))
            wt = torch.from_numpy(w_np[i]).to(device).unsqueeze(0)
            for side, (ai, ti) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
                pts = support_point_positions(wt[:, :, ai], wt[:, :, ti], geom_2[side:side+1])[0].cpu().numpy()
                sq = man_st[side]
                tc = tmat[sq[:-1], sq[1:]]
                for t in range(T_F):
                    sp = sup_ids[int(sq[t])]
                    if sq[t] > 0:
                        g_tot += 1
                        if pts[t, sp, 1] < 0.05:
                            g_ok += 1
                for t in range(T_F - 1):
                    sp = sup_ids[int(sq[t + 1])]
                    spd = float(np.linalg.norm((pts[t + 1, sp] - pts[t, sp])[[0, 2]]) * FPS * 100.0)
                    if tc[t] == STICK:
                        stick_v.append(spd)
                        if pts[t + 1, sp, 1] < 0.05:
                            gstick_v.append(spd)
        eval_out[aname] = {
            "manual_stick_cm_s": float(np.mean(stick_v)),
            "manual_grounded_stick_cm_s": float(np.mean(gstick_v)) if gstick_v else None,
            "grounded_adh_pct": float(g_ok / max(g_tot, 1) * 100.0),
            "root_speed_m_s": float(np.mean(root_spds)),
            "wb_speed_m_s": float(np.mean(wb_spds)),
            "z_diff_vs_uncond": float((z - lat_ref).norm(dim=-1).mean().item()),
            "pos_diff_vs_uncond_m": float((w - w_ref).norm(dim=-1).mean().item()),
        }
        print(f"  [Arm {args.arm} EVAL {aname:8s}] stick={eval_out[aname]['manual_stick_cm_s']:.2f} | "
              f"gstick={eval_out[aname]['manual_grounded_stick_cm_s'] or 0:.2f} | g_adh={eval_out[aname]['grounded_adh_pct']:.1f}% | "
              f"root={eval_out[aname]['root_speed_m_s']:.3f} | z_d={eval_out[aname]['z_diff_vs_uncond']:.3f}", flush=True)
    # Counterfactual sensitivity: manual vs shifted
    eval_out["manual_vs_shifted_note"] = "see z_diff/pos_diff vs uncond and summary"
    (OUT_DIR / f"eval_arm_{args.arm}.json").write_text(json.dumps(eval_out, indent=2) + "\n")
    print(f"=== ARM {args.arm} COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
