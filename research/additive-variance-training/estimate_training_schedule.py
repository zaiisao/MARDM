"""Estimate training-side centered residual prediction error variance V_cent(j, t) for t=0..49."""
import argparse
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.geometry import flat_ankle_to_toe_angle, foot_frame, support_point_positions
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.foot_contact.semantics import STICK, SLIDE, FREE, classify_contact_transitions, support_indices
from models.joint_objective import joint_posterior_terms
from train_physmard import load_generator, motion_feet
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric

FPS = 20.0
RESIDUAL_KEYS = (
    "air_height",
    "contact_height",
    "flat_pitch",
    "other_pitch",
    "stick_speed",
    "slide_speed",
    "free_speed",
)


def extract_res(motion_train, tm, ts, ge, st, lens, air_mean, other_pitch_mean):
    b, f, _ = motion_train.shape
    device = motion_train.device
    phys = motion_train.float() * ts[None, None, :] + tm[None, None, :]
    joints = recover_from_ric(phys, 22)
    valid = torch.arange(f, device=device)[None, None, :] < lens[:, None, None]
    a = torch.stack((joints[:, :, 7], joints[:, :, 8]), dim=1)
    toe = torch.stack((joints[:, :, 10], joints[:, :, 11]), dim=1)
    a_safe = torch.where(valid[..., None], a, torch.zeros_like(a))
    u = torch.zeros_like(a)
    u[..., 0] = 1.0
    toe_safe = torch.where(valid[..., None], toe, a_safe + u)
    pts = support_point_positions(
        a_safe.reshape(b * 2, f, 3), toe_safe.reshape(b * 2, f, 3), ge.reshape(b * 2, 6)
    ).reshape(b, 2, f, 3, 3)
    idx = support_indices(st[:, :, :f])
    chosen = pts.gather(3, idx[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
    height = chosen[..., 1] - torch.where(st[:, :, :f] == 0, air_mean, 0.0)

    _, _, _, pitch = foot_frame(a_safe.reshape(b * 2, f, 3), toe_safe.reshape(b * 2, f, 3))
    pitch = pitch.reshape(b, 2, f)
    flat_ang = flat_ankle_to_toe_angle(ge.reshape(b * 2, 6)).reshape(b, 2)
    fm = (st[:, :, :f] == 1) | (st[:, :, :f] == 2)
    pitch_res = torch.where(fm, pitch - flat_ang[:, :, None], pitch - other_pitch_mean)

    vel = torch.zeros((b, 2, f, 2), device=device)
    classes = torch.full((b, 2, f), -1, device=device, dtype=torch.long)
    if f > 1:
        ci = support_indices(st[:, :, 1:f])
        cur = pts[:, :, 1:].gather(3, ci[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
        prev = pts[:, :, :-1].gather(3, ci[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
        vel[:, :, 1:] = (cur[..., (0, 2)] - prev[..., (0, 2)]) * FPS
        classes[:, :, 1:] = classify_contact_transitions(st[:, :, : f - 1], st[:, :, 1:f])
    return height, pitch_res, vel, classes, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/disk4/jaehoon/physmard_verified_20261217/J3/training_config.json")
    ap.add_argument("--n-batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--seed-offset", type=int, default=77777)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "additive_schedule.json"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    device = torch.device(args.device)
    seed = int(cfg["seed"]) + args.seed_offset
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    data = Path(cfg["dataset_dir"]) / "HumanML3D"
    mn = np.load(data / "Mean.npy").astype("float32")
    sd = np.load(data / "Std.npy").astype("float32")
    mean = torch.tensor(mn, device=device)
    std = torch.tensor(sd, device=device)

    ds = Text2MotionDataset(
        mn, sd, str(data / "train.txt"), "t2m", str(data / "new_joint_vecs"), str(data / "texts"), 4, 196, 20, evaluation=False
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )

    ae = AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(torch.load(cfg["ae_checkpoint"], map_location="cpu", weights_only=False)["ae"])
    ae.to(device).eval().requires_grad_(False)

    model = physmard_manuscript(
        ae_dim=ae.output_emb_width, cond_mode="text", prediction="xstart", use_kl=False,
        contact_conditioning=True, contact_attention_mode="aligned_local",
    ).to(device)
    load_generator(model, cfg["base_checkpoint"], cfg["p0_checkpoint"], "ema")
    model.eval().requires_grad_(False)

    posterior = P3PosteriorConditioner(cfg["p3_checkpoint"], cfg["p3_config"], device).posterior
    posterior.eval().requires_grad_(False)
    cal = {k: float(v) for k, v in posterior.scales().items()}
    air_mean = cal["air_height_mean"]
    other_pitch_mean = cal["other_pitch_mean"]

    batches = []
    with torch.no_grad():
        for b, (captions, motion, lengths) in enumerate(loader):
            if b >= args.n_batches:
                break
            motion = motion.to(device).float()
            lengths = lengths.to(device).long()
            latent = ae.encode(motion)
            text = model.encode_text(captions)
            ankle, toe = motion_feet(motion, lengths, mean, std)
            geom, states, *_ = joint_posterior_terms(posterior, ankle, toe, lengths, text)
            noise = torch.randn_like(latent)
            h_rec, p_rec, v_rec, cl_rec, val_rec = extract_res(
                motion[:, : lengths.max()], mean, std, geom, states[:, :, : lengths.max()], lengths, air_mean, other_pitch_mean
            )
            batches.append((captions, lengths, latent, geom, states, noise, h_rec, p_rec, v_rec, cl_rec, val_rec))

    # Running sum and sum-of-squares per (t, residual) for exact centered variance
    n_steps = model.DiffMLPs.train_diffusion.num_timesteps
    assert n_steps == 50
    schedule = {k: [] for k in RESIDUAL_KEYS}
    counts = {k: [] for k in RESIDUAL_KEYS}

    with torch.no_grad():
        for t in range(n_steps):
            errs = {k: [] for k in RESIDUAL_KEYS}
            for captions, lengths, latent, geom, states, noise, h_rec, p_rec, v_rec, cl_rec, val_rec in batches:
                clean_seq = latent.permute(0, 2, 1)
                seq_t = torch.full((len(lengths),), t, device=device, dtype=torch.long)
                indices, noisy, token_t, token_cond = model.full_mask_probe(
                    clean_seq, captions, lengths // 4, seq_t, geom.reshape(len(lengths), 12), states, noise=noise
                )
                est_tokens = model.DiffMLPs.ddim_x0(noisy, token_t, token_cond, reduced_steps=model.physics_ddim_steps)
                pred_seq = clean_seq.reshape(len(lengths) * 49, 512).index_copy(0, indices, est_tokens).reshape(len(lengths), 49, 512)
                dec = model.decoder_time_major(ae.decode_for_valid_lengths(pred_seq.permute(0, 2, 1), lengths // 4))
                h_hat, p_hat, v_hat, _, _ = extract_res(
                    dec, mean, std, geom, states[:, :, : dec.shape[1]], lengths, air_mean, other_pitch_mean
                )
                f = dec.shape[1]
                st_f = states[:, :, :f]
                air = (st_f == 0) & val_rec
                con = (st_f > 0) & val_rec
                flt = ((st_f == 1) | (st_f == 2)) & val_rec
                oth = (~((st_f == 1) | (st_f == 2))) & val_rec
                v_step = (torch.arange(1, f, device=device)[None, None, :] < lengths[:, None, None])

                if air.any():
                    errs["air_height"].append((h_hat[air] - h_rec[air]).cpu().numpy())
                if con.any():
                    errs["contact_height"].append((h_hat[con] - h_rec[con]).cpu().numpy())
                if flt.any():
                    errs["flat_pitch"].append((p_hat[flt] - p_rec[flt]).cpu().numpy())
                if oth.any():
                    errs["other_pitch"].append((p_hat[oth] - p_rec[oth]).cpu().numpy())
                for cname, cid in (("stick_speed", STICK), ("slide_speed", SLIDE), ("free_speed", FREE)):
                    m = (cl_rec[:, :, 1:] == cid) & v_step
                    if m.any():
                        errs[cname].append((v_hat[:, :, 1:][m] - v_rec[:, :, 1:][m]).cpu().numpy())

            for k in RESIDUAL_KEYS:
                arr = np.concatenate(errs[k], axis=0).astype(np.float64)
                if arr.ndim == 2:
                    v_cent = 0.5 * (float(arr[:, 0].var(ddof=0)) + float(arr[:, 1].var(ddof=0)))
                    counts[k].append(int(arr.shape[0]))
                else:
                    v_cent = float(arr.var(ddof=0))
                    counts[k].append(int(arr.shape[0]))
                schedule[k].append(v_cent)
            if t % 10 == 0 or t == n_steps - 1:
                print(f"t={t:2d}: contact_h={schedule['contact_height'][-1]:.6f}, stick_v={schedule['stick_speed'][-1]:.5f}", flush=True)

    out = {
        "source": "HumanML3D/train.txt (independent of dev_panel_256.json)",
        "n_batches": args.n_batches,
        "batch_size": args.batch_size,
        "n_motions": args.n_batches * args.batch_size,
        "seed": seed,
        "num_timesteps": n_steps,
        "p3_tolerances": cal,
        "v_cent_schedule": schedule,
        "sample_counts": counts,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
