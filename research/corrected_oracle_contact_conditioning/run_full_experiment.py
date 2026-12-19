"""Complete Corrected Oracle Contact-Conditioning Experiment Runner.

Runs ONE checkpoint (`S2-B`, `Corrected_P0`, or `Corrected_J3`) across:
  - 5 prompts: standing, walking, running, jumping, sliding
  - 5 arms: uncond, prior, manual, shifted, shuffled
  - 2 CFG values: 1.0, 4.5
  - 16 matched seeds per prompt (T=100 frames = 5s @ 20 fps)
Also measures layer-by-layer contact-conditioning sensitivity with matched noise/context.

Saves large .npz arrays to /disk4/jaehoon/corrected_oracle_artifacts_20261219/{ckpt}/
and compact JSON metadata/sensitivity to research/corrected_oracle_contact_conditioning/results/.
"""

import argparse
import hashlib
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
from models.foot_contact.geometry import load_support_geometry
from models.foot_contact.inference import sample_text_geometry_and_states
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.foot_contact.posterior import ManuscriptContactPosterior
from models.foot_contact.semantics import STICK, SLIDE, FREE, classify_contact_transitions
from train_physmard import load_generator
from utils.motion_process import recover_from_ric
from utils.train_utils import lengths_to_mask

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
AE_PATH = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
S2B_PATH = Path("/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar")
P0_PATH = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P0_final_5000/checkpoint_005000.pt")
J3_PATH = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/J3/checkpoint_001000.pt")
P3_CKPT = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P3/posterior_update_64.pt")
P3_CFG = Path("/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P3/p3_corrected_config.json")

ART_ROOT = Path("/disk4/jaehoon/corrected_oracle_artifacts_20261219")
OUT_DIR = ROOT / "research" / "corrected_oracle_contact_conditioning" / "results"

T_FRAMES = 100
LAT_LEN = 25
N_SEEDS = 16
SEED_BASE = 3407

PROMPTS = {
    "standing": "A person stands still.",
    "walking": "A person walks forward.",
    "running": "A person runs forward.",
    "jumping": "A person jumps up and down.",
    "sliding": "A person slides across the floor.",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_manual_sequences(T: int = T_FRAMES):
    """Build verified, physically coherent 7-state bilateral sequences [2, T].

    Semantics (models/foot_contact/semantics.py):
      0=airborne (FREE), 1=flat planted (1->1 STICK), 2=flat moving (SLIDE),
      3=forefoot planted (3->3 STICK), 4=forefoot moving (SLIDE),
      5=toe tip planted (5->5 STICK), 6=toe tip moving (SLIDE).
    """
    seqs = {}
    shifts = {}

    # 1. Standing: sustained bilateral flat planting (100% STICK)
    s = np.ones((2, T), dtype=np.int64)
    seqs["standing"] = s
    shifts["standing"] = 25  # circular shift is identity; noted in report

    # 2. Walking: 24-frame cycle (1.2s), 12 flat (1), 2 toe-off (5), 10 airborne (0), 180 deg offset
    w = np.zeros((2, T), dtype=np.int64)
    for t in range(T):
        for side, off in ((0, 0), (1, 12)):
            ph = (t + off) % 24
            w[side, t] = 1 if ph < 12 else (5 if ph < 14 else 0)
    seqs["walking"] = w
    shifts["walking"] = 12  # exact half-cycle phase flip

    # 3. Running: 14-frame cycle (0.7s), 4 flat (1), 1 toe-off (5), 9 airborne (0), 180 deg offset (has flight phase)
    r = np.zeros((2, T), dtype=np.int64)
    for t in range(T):
        for side, off in ((0, 0), (1, 7)):
            ph = (t + off) % 14
            r[side, t] = 1 if ph < 4 else (5 if ph < 5 else 0)
    seqs["running"] = r
    shifts["running"] = 7

    # 4. Jumping: 50-frame cycle (2.5s): bilateral plant (1, 16f), push (5, 2f), flight (0, 16f), land (1, 16f)
    j = np.zeros((2, T), dtype=np.int64)
    for t in range(T):
        ph = t % 50
        st = 1 if ph < 16 else (5 if ph < 18 else (0 if ph < 34 else 1))
        j[:, t] = st
    seqs["jumping"] = j
    shifts["jumping"] = 25

    # 5. Sliding: sustained bilateral flat sliding (alternating 1/2 gives SLIDE regime throughout)
    sl = np.zeros((2, T), dtype=np.int64)
    for t in range(T):
        if t < 10 or t >= T - 10:
            sl[:, t] = 1  # plant at start/end
        else:
            sl[:, t] = 2 if (t % 2 == 0) else 2  # sustained flat moving (2->2 = SLIDE)
    seqs["sliding"] = sl
    shifts["sliding"] = 25

    # Verify exact transition class counts
    stats = {}
    for name, arr in seqs.items():
        tc = classify_contact_transitions(torch.from_numpy(arr[:, :-1]), torch.from_numpy(arr[:, 1:])).numpy()
        n = float(tc.size)
        stats[name] = {
            "shift_frames": shifts[name],
            "STICK_pct": float((tc == STICK).sum() / n * 100.0),
            "SLIDE_pct": float((tc == SLIDE).sum() / n * 100.0),
            "FREE_pct": float((tc == FREE).sum() / n * 100.0),
            "state_occ_pct": [float((arr == k).mean() * 100.0) for k in range(7)],
        }
    return seqs, shifts, stats


def load_ckpt_and_posterior(ckpt_name: str, device: torch.device):
    if ckpt_name == "S2-B":
        model = physmard_manuscript(
            ae_dim=512, cond_mode="text", prediction="xstart",
            use_kl=False, contact_conditioning=True,
        ).to(device)
        b = torch.load(S2B_PATH, map_location="cpu", weights_only=False)
        res = model.load_state_dict(b["ema_mardm"], strict=False)
        posterior = P3PosteriorConditioner(str(P3_CKPT), str(P3_CFG), device).posterior
        meta = {
            "ckpt_path": str(S2B_PATH),
            "ckpt_sha256": sha256_file(S2B_PATH),
            "missing_keys_count": len(res.missing_keys),
            "unexpected_keys_count": len(res.unexpected_keys),
            "attention_mode": "global (historical S2-B)",
            "posterior_source": str(P3_CKPT),
        }
    elif ckpt_name == "Corrected_P0":
        model = physmard_manuscript(
            ae_dim=512, cond_mode="text", prediction="xstart",
            use_kl=False, contact_conditioning=True, contact_attention_mode="aligned_local",
        ).to(device)
        load_generator(model, S2B_PATH, P0_PATH)
        posterior = P3PosteriorConditioner(str(P3_CKPT), str(P3_CFG), device).posterior
        meta = {
            "ckpt_path": str(P0_PATH),
            "ckpt_sha256": sha256_file(P0_PATH),
            "initializer_path": str(S2B_PATH),
            "attention_mode": "aligned_local",
            "posterior_source": str(P3_CKPT),
        }
    elif ckpt_name == "Corrected_J3":
        model = physmard_manuscript(
            ae_dim=512, cond_mode="text", prediction="xstart",
            use_kl=False, contact_conditioning=True, contact_attention_mode="aligned_local",
        ).to(device)
        load_generator(model, S2B_PATH, P0_PATH)
        saved = torch.load(J3_PATH, map_location="cpu", weights_only=False)
        res = model.load_state_dict(saved["ema_contact"], strict=False)
        ps = saved["posterior"]
        anatomy = load_support_geometry()
        sides = ("left", "right")
        posterior = ManuscriptContactPosterior(
            ps["geometry_encoder.feature_mean"], ps["geometry_encoder.feature_sd"],
            torch.tensor([anatomy[s]["mean"] for s in sides]),
            torch.tensor([anatomy[s]["covariance"] for s in sides]),
        )
        posterior.load_state_dict(ps, strict=True)
        meta = {
            "ckpt_path": str(J3_PATH),
            "ckpt_sha256": sha256_file(J3_PATH),
            "base_p0_path": str(P0_PATH),
            "unexpected_keys_count": len(res.unexpected_keys),
            "attention_mode": "aligned_local",
            "posterior_source": f"{J3_PATH}::posterior",
        }
    else:
        raise ValueError(ckpt_name)

    model.eval().requires_grad_(False)
    posterior.to(device).eval().requires_grad_(False)
    scales = {k: float(v.item()) for k, v in posterior.scales().items()}
    meta["fitted_scales"] = scales
    return model, posterior, meta


def measure_layer_sensitivity(model, geom_b, st_dict, caption, device):
    """Measure matched layer-by-layer sensitivity (no noise difference across arms) at t=25."""
    B = geom_b.shape[0]
    ll = torch.full((B,), LAT_LEN, device=device, dtype=torch.long)
    non_pad = lengths_to_mask(ll, LAT_LEN)
    pad_mask = ~non_pad
    mask_in = model.mask_latent.to(device).view(1, 1, 512).expand(B, LAT_LEN, 512)

    g_rng = torch.Generator(device=device)
    g_rng.manual_seed(777)
    z_t = torch.randn((B, LAT_LEN, 512), device=device, generator=g_rng)
    t_flat = torch.full((B * LAT_LEN,), 25, device=device, dtype=torch.long)

    with torch.no_grad():
        cond_vec = model.encode_text([caption] * B)

    def _capture(st_in):
        captures = {"geo_res": [], "con_res": [], "con_out": []}
        hooks = []
        for blk in model.MARTransformer:
            if blk.geometry_cross_attn is not None:
                def _g_hook(mod, inp, out):
                    captures["geo_res"].append((out - inp[0]).detach())
                hooks.append(blk.geometry_cross_attn.register_forward_hook(_g_hook))
            if blk.contact_cross_attn is not None:
                def _c_hook(mod, inp, out):
                    captures["con_res"].append((out - inp[0]).detach())
                    captures["con_out"].append(out.detach())
                hooks.append(blk.contact_cross_attn.register_forward_hook(_c_hook))

        with torch.no_grad():
            if st_in is None:
                contact = None
                c_emb = None
            else:
                contact = model.contact_tokens(geom_b, st_in, pad_mask)
                c_emb = contact[1].detach()
            z_ctx = model.forward(mask_in, cond_vec, pad_mask, force_mask=False, contact=contact)
            x0_hat = model.DiffMLPs.net(z_t.reshape(-1, 512), t_flat, z_ctx.reshape(-1, z_ctx.shape[-1])).reshape(B, LAT_LEN, 512)

        for h in hooks:
            h.remove()
        return {
            "c_emb": c_emb,
            "geo_res": captures["geo_res"],
            "con_res": captures["con_res"],
            "con_out": captures["con_out"],
            "z_ctx": z_ctx.detach(),
            "x0_hat": x0_hat.detach(),
        }

    outs = {k: _capture(v) for k, v in st_dict.items()}
    ref = outs["manual"]

    def _l2(a, b):
        if a is None or b is None:
            return None
        return float((a - b).norm(dim=-1).mean().item())

    def _list_l2(la, lb):
        if not la or not lb:
            return []
        return [float((a - b).norm(dim=-1).mean().item()) for a, b in zip(la, lb)]

    summary = {
        "n_geo_blocks": len(ref["geo_res"]),
        "n_con_blocks": len(ref["con_res"]),
        "manual_geo_residual_norm_mean": float(np.mean([x.norm(dim=-1).mean().item() for x in ref["geo_res"]])) if ref["geo_res"] else 0.0,
        "manual_con_residual_norm_mean": float(np.mean([x.norm(dim=-1).mean().item() for x in ref["con_res"]])) if ref["con_res"] else 0.0,
        "diffs_vs_manual": {},
    }
    for k, o in outs.items():
        if k == "manual":
            continue
        con_d = _list_l2(o["con_res"], ref["con_res"])
        geo_d = _list_l2(o["geo_res"], ref["geo_res"])
        summary["diffs_vs_manual"][k] = {
            "contact_emb_l2": _l2(o["c_emb"], ref["c_emb"]),
            "geo_attn_res_l2_mean": float(np.mean(geo_d)) if geo_d else None,
            "con_attn_res_l2_mean": float(np.mean(con_d)) if con_d else None,
            "con_attn_res_l2_per_block": con_d,
            "mar_output_l2": _l2(o["z_ctx"], ref["z_ctx"]),
            "diff_x0_t25_l2": _l2(o["x0_hat"], ref["x0_hat"]),
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", choices=["S2-B", "Corrected_P0", "Corrected_J3"], required=True)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_art = ART_ROOT / args.ckpt
    ckpt_art.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_mean = torch.as_tensor(np.load(DATA_ROOT / "Mean.npy")[:67].astype(np.float32), device=device)
    train_std = torch.as_tensor(np.load(DATA_ROOT / "Std.npy")[:67].astype(np.float32), device=device)

    ae = AE_models["AE_Model"](input_width=67).to(device).eval()
    ae.load_state_dict(torch.load(AE_PATH, map_location="cpu", weights_only=False)["ae"], strict=True)
    ae.requires_grad_(False)

    model, posterior, meta = load_ckpt_and_posterior(args.ckpt, device)
    manual_seqs, shifts, seq_stats = build_manual_sequences(T_FRAMES)

    print(f"=== {args.ckpt} | {meta['attention_mode']} | path={meta['ckpt_path']} ===", flush=True)

    # Save shared manual sequence metadata once
    (OUT_DIR / "manual_sequences_meta.json").write_text(json.dumps(seq_stats, indent=2) + "\n")

    layer_sens = {}
    manifest = {"ckpt": args.ckpt, "meta": meta, "artifacts": {}}

    for pname, caption in PROMPTS.items():
        # Independent RNG stream for contact prior sampling (identical geometry across all 5 arms!)
        seed_all(SEED_BASE + hash(pname) % 1000)
        with torch.no_grad():
            text_emb = model.encode_text([caption] * N_SEEDS).float()
            g_prior, s_prior = sample_text_geometry_and_states(
                posterior, posterior.contact_prior,
                text_emb,
                torch.full((N_SEEDS,), T_FRAMES, device=device, dtype=torch.long),
                T_FRAMES,
            )
        # Keep geometry IDENTICAL across all conditioned arms
        geom_fixed = g_prior.clone()  # [N_SEEDS, 12]
        st_manual_b = torch.from_numpy(manual_seqs[pname]).to(device).unsqueeze(0).expand(N_SEEDS, 2, T_FRAMES).contiguous()
        st_shifted_b = torch.from_numpy(np.roll(manual_seqs[pname], shifts[pname], axis=1)).to(device).unsqueeze(0).expand(N_SEEDS, 2, T_FRAMES).contiguous()
        rng = np.random.default_rng(2026)
        st_shuf_b = torch.from_numpy(manual_seqs[pname][:, rng.permutation(T_FRAMES)]).to(device).unsqueeze(0).expand(N_SEEDS, 2, T_FRAMES).contiguous()

        st_arms = {
            "uncond": None,
            "prior": s_prior,
            "manual": st_manual_b,
            "shifted": st_shifted_b,
            "shuffled": st_shuf_b,
        }

        # Layer-by-layer sensitivity (matched noise/context at t=25)
        layer_sens[pname] = measure_layer_sensitivity(model, geom_fixed, st_arms, caption, device)
        d_un = layer_sens[pname]["diffs_vs_manual"]["uncond"]
        d_sh = layer_sens[pname]["diffs_vs_manual"]["shifted"]
        print(f"  [SENS {pname:8s}] con_res={layer_sens[pname]['manual_con_residual_norm_mean']:.4f} | "
              f"mar(man-shf)={d_sh['mar_output_l2']:.4f} | x0(man-shf)={d_sh['diff_x0_t25_l2']:.4f} | "
              f"x0(man-unc)={d_un['diff_x0_t25_l2']:.4f}", flush=True)

        # Generate all 5 arms at CFG=1.0 and CFG=4.5 with matched seeds!
        for cfg in (1.0, 4.5):
            save_dict = {
                "geom": geom_fixed.cpu().numpy().astype(np.float32),
                "manual_states": manual_seqs[pname].astype(np.int8),
                "shift_frames": np.int32(shifts[pname]),
            }
            for aname, s_in in st_arms.items():
                # Identical generation RNG across all 5 arms
                seed_all(SEED_BASE)
                ll = torch.full((N_SEEDS,), LAT_LEN, device=device, dtype=torch.long)
                g_in = None if s_in is None else geom_fixed
                with torch.inference_mode():
                    z = model.generate(
                        [caption] * N_SEEDS, ll, timesteps=18, cond_scale=cfg, temperature=1.0,
                        geometry=g_in, contact_states=s_in,
                    )
                    dec = model.decoder_time_major(ae.decode(z)).float()
                    ric = dec * train_std[None, None] + train_mean[None, None]
                    world = recover_from_ric(ric, 22)
                save_dict[f"z_{aname}"] = z.cpu().numpy().astype(np.float32)
                save_dict[f"world_{aname}"] = world.cpu().numpy().astype(np.float32)
                if s_in is not None:
                    save_dict[f"states_{aname}"] = s_in.cpu().numpy().astype(np.int8)

            out_npz = ckpt_art / f"{pname}_cfg{cfg}.npz"
            np.savez_compressed(out_npz, **save_dict)
            manifest["artifacts"][f"{pname}_cfg{cfg}"] = str(out_npz)
            print(f"    saved {out_npz.name}", flush=True)

    (OUT_DIR / f"layer_sensitivity_{args.ckpt}.json").write_text(json.dumps(layer_sens, indent=2) + "\n")
    (OUT_DIR / f"manifest_{args.ckpt}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"=== {args.ckpt} COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
