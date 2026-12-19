"""First Physics-Informed CAWD Training Experiment (Arms A, B, C).

Arm A: Continued native CAWD-MARDM diffusion training (matched-budget control).
Arm B: Diffusion + frozen P3 contact-conditioned velocity NLL (PDF-aligned, no c_PIDM/inv-var).
Arm C: Diffusion + frozen P3 complete physical NLL (height + pitch + velocity).

All arms initialize from cawd_mardm_step003000.pt, use frozen F_cawd_step10000 AE,
and run 3,000 additional updates with identical seed, data order, LR, and EMA.
"""

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact.likelihood import PhysicalObservationLikelihood
from utils.cawd_adapter import CAWDAdapter
from utils.datasets import Text2MotionDataset
from utils.train_utils import update_ema
from research.cawd_mardm_baseline.train_cawd_mardm import physical_metrics

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
CAWD_AE_CKPT = Path("/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt")
CAWD_STATS = ROOT / "research" / "cawd_ae" / "results" / "cawd_stats.npz"
INIT_CKPT = Path("/disk4/jaehoon/cawd_mardm_baseline_20261219/cawd_mardm_step003000.pt")
P3_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt")
PANEL_PATH = ROOT / "research" / "historical-physical-evaluation" / "dev_panel_256.json"
CKPT_BASE = Path("/disk4/jaehoon/cawd_physics_informed_20261219")
OUT_DIR = ROOT / "research" / "cawd_physics_informed_training" / "results"

SEED = 3407
BATCH_SIZE = 64
N_UPDATES = 3000
LR = 1e-4
SAVE_STEPS = (500, 1000, 2000, 3000)
LOG_EVERY = 100
LEFT_ANKLE, LEFT_TOE = 7, 10
RIGHT_ANKLE, RIGHT_TOE = 8, 11


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_p3_likelihood(device):
    blob = torch.load(P3_CKPT, map_location="cpu", weights_only=False)
    sd = blob["state_dict"]
    lik = PhysicalObservationLikelihood().to(device).eval()
    lik.load_state_dict({k: sd[k] for k in lik.state_dict().keys() if k in sd}, strict=True)
    for p in lik.parameters():
        p.requires_grad_(False)
    return lik


def compute_batch_physics_nll(lik, world_pred, world_ref, lengths, mode):
    """Exact frozen P3 physical NLL on decoded world_pred using contact states inferred on world_ref."""
    B, T = world_pred.shape[:2]
    world_ref = world_ref[:, :T]
    lengths = lengths.clamp(max=T)
    device = world_pred.device
    valid = torch.arange(T, device=device)[None] < lengths[:, None]
    valid_e = (torch.arange(T - 1, device=device)[None] + 1) < lengths[:, None]
    geom = torch.zeros(B, 6, device=device)
    geom[:, 0] = 0.05; geom[:, 1] = 0.05; geom[:, 2] = 0.12

    total_nll = world_pred.new_tensor(0.0)
    for ank_i, toe_i in ((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE)):
        with torch.no_grad():
            ref_f_ll, _ = lik.compatibility(world_ref[:, :, ank_i], world_ref[:, :, toe_i], geom, lengths)
            st = ref_f_ll.argmax(dim=-1)  # [B, T] contact path from recorded reference
        f_ll, e_ll = lik.compatibility(world_pred[:, :, ank_i], world_pred[:, :, toe_i], geom, lengths)
        b_idx = torch.arange(B, device=device)[:, None]
        t_idx = torch.arange(T, device=device)[None, :]
        te_idx = torch.arange(T - 1, device=device)[None, :]
        fn = -(f_ll[b_idx, t_idx, st] * valid).sum() / valid.sum().clamp_min(1)
        vn = -(e_ll[b_idx, te_idx, st[:, :-1], st[:, 1:]] * valid_e).sum() / valid_e.sum().clamp_min(1)
        if mode == "B":
            total_nll = total_nll + vn
        elif mode == "C":
            total_nll = total_nll + fn + vn
    return 0.5 * total_nll


def eval_panel(model, ae, adapter, panel_items, cfg_val, device):
    model.eval()
    world_list = []
    lengths_out = np.zeros(len(panel_items), dtype=np.int32)
    ric_out = np.zeros((len(panel_items), 196, 67), dtype=np.float32)
    for bi in range(0, len(panel_items), 8):
        batch = panel_items[bi : bi + 8]
        caps = [r["caption"] for r in batch]
        frames = torch.tensor([int(r["frames"]) for r in batch], device=device, dtype=torch.long)
        lat_lens = frames // 4
        seed = int(batch[0]["paired_generation_seed"])
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            z = model.generate(caps, lat_lens, timesteps=18, cond_scale=cfg_val, temperature=1.0)
            dec = ae.decode_for_valid_lengths(z, lat_lens)
            if dec.shape[-1] != 67 and dec.shape[1] == 67:
                dec = dec.transpose(1, 2)
            ric_b = adapter.decode_cawd_norm_to_ric(dec, frames)
            world_b = adapter.decode_cawd_norm_to_world_joints(dec, frames)
        for j in range(len(batch)):
            L = int(frames[j].item())
            lengths_out[bi + j] = L
            ric_out[bi + j, :L] = ric_b[j, :L].cpu().numpy()
            world_list.append(world_b[j, :L].cpu().numpy())
    return world_list, ric_out, lengths_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "B", "C"], required=True)
    ap.add_argument("--steps", type=int, default=N_UPDATES)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = CKPT_BASE / f"arm_{args.arm}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

    adapter = CAWDAdapter(CAWD_STATS, lam=0.10).to(device)
    ae = AE_models["AE_Model"](input_width=67).to(device).eval()
    ae.load_state_dict(torch.load(CAWD_AE_CKPT, map_location="cpu", weights_only=False)["ae"], strict=True)
    for p in ae.parameters():
        p.requires_grad_(False)

    lik = load_p3_likelihood(device)

    mardm = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="text", prediction="xstart").to(device)
    init_blob = torch.load(INIT_CKPT, map_location="cpu", weights_only=False)
    mardm.load_state_dict(init_blob["mardm"], strict=True)
    ema_mardm = copy.deepcopy(mardm).eval()
    if "ema_mardm" in init_blob:
        ema_mardm.load_state_dict(init_blob["ema_mardm"], strict=True)

    opt = torch.optim.AdamW(mardm.parameters(), lr=LR, weight_decay=0.0, betas=(0.9, 0.99))

    zero_mean = np.zeros(67, dtype=np.float32)
    unit_std = np.ones(67, dtype=np.float32)
    train_ds = Text2MotionDataset(
        zero_mean, unit_std, str(DATA_ROOT / "train.txt"), "t2m",
        str(DATA_ROOT / "new_joint_vecs"), str(DATA_ROOT / "texts"),
        unit_length=4, max_motion_length=196, max_text_length=20, evaluation=False,
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, drop_last=True, num_workers=4, shuffle=True)
    data_iter = iter(train_loader)

    log = []
    non_finite_steps = 0
    t0 = time.time()
    print(f"=== Starting Arm {args.arm} for {args.steps} updates from {INIT_CKPT.name} ===", flush=True)

    for step in range(1, args.steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        captions, ric_raw, m_lens = batch
        ric_raw = ric_raw[:, :, :67].float().to(device)
        m_lens = m_lens.long().to(device)
        lat_lens = m_lens // 4

        with torch.no_grad():
            cawd_norm = adapter.encode_ric_to_cawd_norm(ric_raw, m_lens)
            z_gt = ae.encode(cawd_norm)
            if z_gt.shape[1] != 512 and z_gt.shape[2] == 512:
                z_gt = z_gt.transpose(1, 2)  # [B, 512, T_lat]
            if args.arm in ("B", "C"):
                world_ref = adapter.decode_cawd_norm_to_world_joints(cawd_norm, m_lens)

        mardm.train()
        opt.zero_grad(set_to_none=True)

        # Native MARDM diffusion loss
        loss_diff = mardm.forward_loss(z_gt, captions, lat_lens)
        loss_phys = torch.tensor(0.0, device=device)

        if args.arm in ("B", "C"):
            # Differentiable clean latent prediction on a subset of batch (16) for speed & exact grad flow
            sub_B = min(16, z_gt.shape[0])
            z_sub = z_gt[:sub_B].transpose(1, 2)  # [sub_B, T_lat, 512]
            ll_sub = lat_lens[:sub_B]
            ml_sub = m_lens[:sub_B]
            # Single-step x0 prediction from forward-noised z_sub at random DDPM50 timestep
            ac_raw = mardm.DiffMLPs.train_diffusion.alphas_cumprod if hasattr(mardm.DiffMLPs, "train_diffusion") else mardm.DiffMLPs.diffusion.alphas_cumprod
            ac = torch.as_tensor(ac_raw, device=device, dtype=torch.float32)
            t_idx = torch.randint(0, len(ac), (sub_B,), device=device)
            noise = torch.randn_like(z_sub)
            a_t = ac[t_idx].view(sub_B, 1, 1)
            z_t = a_t.sqrt() * z_sub + (1.0 - a_t).sqrt() * noise
            with torch.no_grad():
                cond_vec = mardm.encode_text(list(captions[:sub_B]))
                c_flat = mardm.cond_emb(cond_vec).unsqueeze(1).expand(sub_B, z_sub.shape[1], -1).reshape(-1, mardm.cond_emb(cond_vec).shape[-1])
            t_flat = t_idx.unsqueeze(1).expand(sub_B, z_sub.shape[1]).reshape(-1)
            x0_hat = mardm.DiffMLPs.net(z_t.reshape(-1, 512), t_flat, c_flat).reshape(sub_B, z_sub.shape[1], 512)
            # Differentiable decode through frozen AE -> CAWD -> world joints
            dec = ae.decode_for_valid_lengths(x0_hat.transpose(1, 2), ll_sub)
            if dec.shape[-1] != 67 and dec.shape[1] == 67:
                dec = dec.transpose(1, 2)
            world_pred = adapter.decode_cawd_norm_to_world_joints(dec, ml_sub)
            loss_phys = compute_batch_physics_nll(lik, world_pred, world_ref[:sub_B], ml_sub, args.arm)

        loss = loss_diff + loss_phys
        if not torch.isfinite(loss):
            non_finite_steps += 1
            print(f"[WARN] Non-finite loss at step {step}: diff={loss_diff.item()}, phys={loss_phys.item()}", flush=True)
            continue

        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(mardm.parameters(), 1.0).item())
        opt.step()
        update_ema(mardm, ema_mardm, 0.999)

        if step % LOG_EVERY == 0 or step == 1:
            elapsed = time.time() - t0
            rec = {
                "step": step, "loss_total": float(loss.item()),
                "loss_diff": float(loss_diff.item()), "loss_phys": float(loss_phys.item()),
                "grad_norm": gnorm, "elapsed_s": elapsed, "non_finite_steps": non_finite_steps,
            }
            log.append(rec)
            print(f"[Arm {args.arm}] step {step:4d}/{args.steps} | diff={rec['loss_diff']:.4f} | "
                  f"phys={rec['loss_phys']:.4f} | gnorm={gnorm:.3f} | {elapsed:.1f}s", flush=True)

        if step in SAVE_STEPS or step == args.steps:
            ck_path = ckpt_dir / f"step_{step:04d}.pt"
            torch.save({"mardm": mardm.state_dict(), "ema_mardm": ema_mardm.state_dict(), "step": step, "arm": args.arm}, ck_path)

    (OUT_DIR / f"arm_{args.arm}_train_log.json").write_text(json.dumps(log, indent=2) + "\n")

    # Final 64-motion panel evaluation (raw & ema, CFG=1.0 & 4.5)
    panel_items = json.loads(PANEL_PATH.read_text())["items"][:64]
    eval_res = {"arm": args.arm, "steps": args.steps, "non_finite_steps": non_finite_steps, "variants": {}}
    for vname, net in (("raw", mardm), ("ema", ema_mardm)):
        eval_res["variants"][vname] = {}
        for cfg in (1.0, 4.5):
            w_list, ric_arr, lens_arr = eval_panel(net, ae, adapter, panel_items, cfg, device)
            m = physical_metrics(w_list)
            eval_res["variants"][vname][f"cfg{cfg}"] = m
            np.savez_compressed(
                OUT_DIR / f"arm_{args.arm}_{vname}_cfg{cfg}.npz",
                ric=ric_arr, lengths=lens_arr, motion_ids=np.asarray([r["motion_id"] for r in panel_items]),
            )
            print(f"[Arm {args.arm} EVAL] {vname} CFG={cfg}: ng={m['near_ground_speed_cm_s']['mean']:.2f} cm/s, "
                  f"root={m['root_speed_m_s']:.3f}, wb={m['whole_body_speed_m_s']:.3f}, "
                  f"jerk={m['foot_jerk_mean_m_s3']:.1f}", flush=True)

    (OUT_DIR / f"arm_{args.arm}_eval.json").write_text(json.dumps(eval_res, indent=2) + "\n")
    print(f"=== ARM {args.arm} COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
