"""Train CAWD-based MARDM-DDPM-XL baseline (no physical likelihood, no auxiliary losses)
and evaluate text-conditioned generation under CFG=1.0 and CFG=4.5 (MAR=18, DDPM50).
"""

import csv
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
from utils.cawd_adapter import CAWDAdapter
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric
from utils.train_utils import update_ema, update_lr_warm_up

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
CAWD_AE_CKPT = Path("/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt")
CAWD_STATS = ROOT / "research" / "cawd_ae" / "results" / "cawd_stats.npz"
PANEL_PATH = ROOT / "research" / "historical-physical-evaluation" / "dev_panel_256.json"
CKPT_OUT = Path("/disk4/jaehoon/cawd_mardm_baseline_20261219")
OUT_DIR = ROOT / "research" / "cawd_mardm_baseline" / "results"

SEED = 3407
BATCH_SIZE = 64
N_UPDATES = 3000
WARMUP = 500
LR = 2e-4
SAVE_STEPS = (1000, 2000, 3000)
LOG_EVERY = 100
FPS = 20.0
FEET_IDX = [7, 8, 10, 11]
UPPER_IDX = list(range(12, 22))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def physical_metrics(world_list: list):
    near_ground_l, stick_l, all_vel_l = [], [], []
    phase_vel_l = {0: [], 1: [], 2: [], 3: []}
    root_spd_l, root_trv_l, swing_l, wb_l, up_l, pen_l, jerk_l, acc_l = [], [], [], [], [], [], [], []
    root_contrib_l, rel_contrib_l, cancel_l = [], [], []

    for w in world_list:
        T = len(w)
        v = np.diff(w, axis=0) * FPS
        acc = np.diff(v, axis=0) * FPS
        jerk = np.diff(w, n=3, axis=0) * (FPS ** 3)
        f_xz_vel = v[:, FEET_IDX][:, :, [0, 2]]
        f_xz_spd = np.linalg.norm(f_xz_vel, axis=-1) * 100.0  # cm/s
        f_y = np.minimum(w[:-1, FEET_IDX, 1], w[1:, FEET_IDX, 1])

        ng_mask = f_y < 0.08
        st_mask = (f_y < 0.08) & (f_xz_spd < 20.0)
        if np.any(ng_mask):
            near_ground_l.append(f_xz_spd[ng_mask])
        if np.any(st_mask):
            stick_l.append(f_xz_spd[st_mask])
        all_vel_l.append(f_xz_spd.reshape(-1))

        ph = np.arange(T - 1) % 4
        for p_i in range(4):
            phase_vel_l[p_i].append(f_xz_spd[ph == p_i].reshape(-1))

        rs = np.linalg.norm(v[:, 0, [0, 2]], axis=-1)
        root_spd_l.append(float(rs.mean()))
        root_trv_l.append(float((rs / FPS).sum()))
        if np.any(~ng_mask):
            swing_l.append(float(np.linalg.norm(v[:, FEET_IDX], axis=-1)[~ng_mask].mean()))
        wb_l.append(float(np.linalg.norm(v, axis=-1).mean()))
        up_l.append(float(np.linalg.norm(v[:, UPPER_IDX], axis=-1).mean()))
        pen_l.append(float(np.maximum(0.0, -w[:, FEET_IDX, 1]).mean()))
        acc_l.append(float(np.linalg.norm(acc[:, FEET_IDX], axis=-1).mean()))
        jerk_l.append(float(np.linalg.norm(jerk[:, FEET_IDX], axis=-1).mean()))

        # Root vs relative foot horizontal velocity coordination
        r_v = v[:, 0:1, [0, 2]]
        rel_v = f_xz_vel - r_v
        rn = np.linalg.norm(r_v, axis=-1).mean()
        ln = np.linalg.norm(rel_v, axis=-1).mean()
        fn = np.linalg.norm(f_xz_vel, axis=-1).mean()
        root_contrib_l.append(float(rn))
        rel_contrib_l.append(float(ln))
        cancel_l.append(float(1.0 - fn / max(rn + ln, 1e-8)))

    ng = np.concatenate(near_ground_l)
    st = np.concatenate(stick_l)
    return {
        "n_motions": len(world_list),
        "near_ground_speed_cm_s": {
            "mean": float(ng.mean()), "sd": float(ng.std()),
            "q50": float(np.median(ng)), "q90": float(np.quantile(ng, 0.90)), "q95": float(np.quantile(ng, 0.95)),
            "gt_5": float((ng > 5.0).mean()), "gt_10": float((ng > 10.0).mean()), "gt_20": float((ng > 20.0).mean()),
        },
        "sticking_lt20_speed_cm_s": {"mean": float(st.mean()), "q50": float(np.median(st)), "q90": float(np.quantile(st, 0.90))},
        "four_phase_foot_speed_cm_s": {str(p): float(np.concatenate(phase_vel_l[p]).mean()) for p in range(4)},
        "root_speed_m_s": float(np.mean(root_spd_l)),
        "root_travel_m": float(np.mean(root_trv_l)),
        "swing_foot_speed_m_s": float(np.mean(swing_l)),
        "whole_body_speed_m_s": float(np.mean(wb_l)),
        "upper_body_speed_m_s": float(np.mean(up_l)),
        "foot_pen_mean_m": float(np.mean(pen_l)),
        "foot_acc_mean_m_s2": float(np.mean(acc_l)),
        "foot_jerk_mean_m_s3": float(np.mean(jerk_l)),
        "root_vs_rel_coordination": {
            "root_speed_m_s": float(np.mean(root_contrib_l)),
            "rel_foot_speed_m_s": float(np.mean(rel_contrib_l)),
            "cancellation_ratio": float(np.mean(cancel_l)),
        },
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

    # Load frozen CAWD AE and adapter
    adapter = CAWDAdapter(CAWD_STATS, lam=0.10).to(device)
    ae = AE_models["AE_Model"](input_width=67).to(device).eval()
    blob = torch.load(CAWD_AE_CKPT, map_location="cpu", weights_only=False)
    ae.load_state_dict(blob["ae"], strict=True)
    for p in ae.parameters():
        p.requires_grad_(False)

    # Text2MotionDataset returns cropped motions; pass zero mean & unit std so we receive UNNORMALIZED RIC crops
    # and convert to CAWD *after* cropping!
    zero_mean = np.zeros(67, dtype=np.float32)
    unit_std = np.ones(67, dtype=np.float32)
    train_ds = Text2MotionDataset(
        zero_mean, unit_std, str(DATA_ROOT / "train.txt"), "t2m",
        str(DATA_ROOT / "new_joint_vecs"), str(DATA_ROOT / "texts"),
        unit_length=4, max_motion_length=196, max_text_length=20, evaluation=False,
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, drop_last=True, num_workers=4, shuffle=True)

    mardm = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="text", prediction="xstart").to(device)
    import copy
    ema_mardm = copy.deepcopy(mardm).eval()
    for p in ema_mardm.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(mardm.parameters(), betas=(0.9, 0.99), lr=LR, weight_decay=1e-5)

    history, ckpt_hashes = [], {}
    step = 0
    t0 = time.time()
    print(f"\n=== Training CAWD MARDM-DDPM-XL ({N_UPDATES} updates, no physics loss) ===", flush=True)

    while step < N_UPDATES:
        mardm.train()
        for conds, ric_motion, m_lens in train_loader:
            step += 1
            if step <= WARMUP:
                update_lr_warm_up(step, WARMUP, optimizer, LR)
            ric_motion = ric_motion.detach().float().to(device)
            m_lens = m_lens.detach().long().to(device)

            with torch.no_grad():
                cawd_norm = adapter.encode_ric_to_cawd_norm(ric_motion, lengths=m_lens)
                latent = ae.encode(cawd_norm)
                latent_lens = m_lens // 4

            loss = mardm.forward_loss(latent, conds, latent_lens)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mardm.parameters(), 1.0)
            optimizer.step()
            update_ema(mardm, ema_mardm, 0.9999)

            if step % LOG_EVERY == 0 or step == N_UPDATES:
                history.append({"step": step, "loss": float(loss.item()), "lr": optimizer.param_groups[0]["lr"]})
                print(f"  [CAWD-MARDM] step={step:5d}: loss={loss.item():.5f} lr={optimizer.param_groups[0]['lr']:.2e} [{time.time()-t0:.1f}s]", flush=True)

            if step in SAVE_STEPS:
                cp = CKPT_OUT / f"cawd_mardm_step{step:06d}.pt"
                torch.save({"mardm": mardm.state_dict(), "ema_mardm": ema_mardm.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, cp)
                ckpt_hashes[str(step)] = {"path": str(cp), "sha256": sha256(cp)}

            if step >= N_UPDATES:
                break

    # Evaluate CFG=1.0 and CFG=4.5 on 64 motions from dev_panel_256.json (MAR=18, DDPM50)
    panel_items = json.loads(PANEL_PATH.read_text())["items"][:64]
    eval_results = {}
    ema_mardm.eval()

    for cfg_val in (1.0, 4.5):
        print(f"\n=== Generating 64 motions (CFG={cfg_val}, MAR=18) ===", flush=True)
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
                z = ema_mardm.generate(captions, lat_lens, timesteps=18, cond_scale=cfg_val, temperature=1.0)
                world_b, cawd_norm_b = adapter.decode_latents_to_world_joints(ae, z, lat_lens, frame_lengths=frames)
                ric_b = adapter.decode_cawd_norm_to_ric(cawd_norm_b, lengths=frames)
            for j in range(len(batch)):
                L = int(frames[j].item())
                lengths_out[bi + j] = L
                ric_out[bi + j, :L] = ric_b[j, :L].cpu().numpy()
                world_list.append(world_b[j, :L].cpu().numpy())

        tag = f"cfg{cfg_val}"
        np.savez_compressed(
            OUT_DIR / f"cawd_mardm_gen_{tag}.npz",
            ric=ric_out, lengths=lengths_out, motion_ids=np.asarray([r["motion_id"] for r in panel_items]),
        )
        eval_results[tag] = physical_metrics(world_list)
        print(f"  CFG={cfg_val}: near_ground={eval_results[tag]['near_ground_speed_cm_s']['mean']:.2f} cm/s, "
              f"root_spd={eval_results[tag]['root_speed_m_s']:.3f} m/s, "
              f"4phase={eval_results[tag]['four_phase_foot_speed_cm_s']}", flush=True)

    (OUT_DIR / "cawd_mardm_train_log.json").write_text(json.dumps({
        "config": {"seed": SEED, "batch_size": BATCH_SIZE, "updates": N_UPDATES, "warmup": WARMUP, "lr": LR, "ae_ckpt": str(CAWD_AE_CKPT), "ae_sha256": sha256(CAWD_AE_CKPT)},
        "checkpoints": ckpt_hashes,
        "history": history,
    }, indent=2) + "\n")
    (OUT_DIR / "cawd_mardm_eval.json").write_text(json.dumps(eval_results, indent=2) + "\n")
    print("\n=== CAWD MARDM BASELINE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
