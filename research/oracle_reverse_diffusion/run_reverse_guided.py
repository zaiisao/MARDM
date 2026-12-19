"""Actual Oracle-Guided Reverse Diffusion (inside DDPM50 sampling loop).

Synchronized reverse-diffusion sampler over the full assembled latent sequence `z_t`:
At each reverse step t = T_diff-1 .. 0:
  1. Predict clean latent `x0_hat` from `z_t` via MARDM DiffMLPs conditioned on MARTransformer context.
  2. Decode `x0_hat` through frozen differentiable AE -> world joints.
  3. Compute exact frozen P3 PhysicalObservationLikelihood NLL using FIXED contact states.
  4. Apply gradient correction directly to `x0_hat` inside the reverse step (NO post-gen optimization).
  5. Compute exact DDPM posterior mean mu(z_t, x0_hat_corr) and sample z_{t-1}.

Exports chronological per-timestep trace (`results/reverse_trace.json`) verifying corrections
occur INSIDE reverse diffusion while remaining denoising steps execute.
"""

import json
import random
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import clip
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact.geometry import FPS, support_point_positions
from models.foot_contact.likelihood import PhysicalObservationLikelihood
from models.foot_contact.semantics import STICK, SLIDE, FREE, classify_contact_transitions
from utils.cawd_adapter import CAWDAdapter
from utils.motion_process import recover_from_ric
from utils.train_utils import lengths_to_mask

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
NAT_PRE_AE_CKPT = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
NAT_S2B_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar")
CAWD_AE_CKPT = Path("/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt")
CAWD_GEN_CKPT = Path("/disk4/jaehoon/cawd_physics_informed_20261219/arm_A/step_3000.pt")
CAWD_STATS = ROOT / "research" / "cawd_ae" / "results" / "cawd_stats.npz"
P3_LIK_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt")
ORACLE_PATH = ROOT / "research" / "oracle_physics_guided_diffusion" / "results" / "manual_walking_oracle_states.npy"
OUT_DIR = ROOT / "research" / "oracle_reverse_diffusion" / "results"

LEFT_ANKLE, LEFT_TOE = 7, 10
RIGHT_ANKLE, RIGHT_TOE = 8, 11
FEET_IDX = [7, 8, 10, 11]
T_FRAMES = 100
LAT_LEN = 25
N_SEEDS = 16
PROMPT = "A person walks forward."


def compute_oracle_nll(lik, world, st_tensor, geom_b, mode="full"):
    B, T = world.shape[:2]
    device = world.device
    lens = torch.full((B,), T, device=device, dtype=torch.long)
    total = world.new_tensor(0.0)
    bi = torch.arange(B, device=device)[:, None]
    ti = torch.arange(T, device=device)[None, :]
    tei = torch.arange(T - 1, device=device)[None, :]
    for side, (ai, ti_j) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
        f_ll, e_ll = lik.compatibility(world[:, :, ai], world[:, :, ti_j], geom_b[:, side], lens)
        s = st_tensor[:, side]
        fn = -f_ll[bi, ti, s].mean()
        vn = -e_ll[bi, tei, s[:, :-1], s[:, 1:]].mean()
        total = total + (vn if mode == "vel_only" else (fn + vn))
    return 0.5 * total


def synchronized_reverse_ddpm(
    gen_m, decode_fn, lik, st_tensor, geom_b, cfg, device,
    mode="full", step_size=0.0, seed=3407, record_trace=False,
):
    """Synchronized DDPM50 reverse diffusion over the full assembled sequence [N_SEEDS, LAT_LEN, 512]."""
    diff = gen_m.DiffMLPs.diffusion if hasattr(gen_m.DiffMLPs, "diffusion") else gen_m.DiffMLPs.train_diffusion
    alphas_cumprod = torch.as_tensor(diff.alphas_cumprod, device=device, dtype=torch.float32)
    alphas_cumprod_prev = torch.as_tensor(diff.alphas_cumprod_prev, device=device, dtype=torch.float32)
    betas = torch.as_tensor(diff.betas, device=device, dtype=torch.float32)
    n_steps = len(alphas_cumprod)

    # Separate RNG stream for diffusion sampling
    g_rng = torch.Generator(device=device)
    g_rng.manual_seed(seed)

    caps = [PROMPT] * N_SEEDS
    ll = torch.full((N_SEEDS,), LAT_LEN, device=device, dtype=torch.long)
    non_pad = lengths_to_mask(ll, LAT_LEN)
    mask_in = gen_m.mask_latent.to(device).view(1, 1, 512).expand(N_SEEDS, LAT_LEN, 512)

    with torch.no_grad():
        cond_vec = gen_m.encode_text(caps)
        z_ctx_c = gen_m.forward(mask_in, cond_vec, ~non_pad, force_mask=False)
        z_ctx_u = gen_m.forward(mask_in, cond_vec, ~non_pad, force_mask=True) if cfg != 1.0 else None

    z_t = torch.randn((N_SEEDS, LAT_LEN, 512), device=device, generator=g_rng)
    trace = []
    n_corr = 0

    for t in range(n_steps - 1, -1, -1):
        t_flat = torch.full((N_SEEDS * LAT_LEN,), t, device=device, dtype=torch.long)
        zt_flat = z_t.reshape(-1, 512)
        with torch.no_grad():
            x0_c = gen_m.DiffMLPs.net(zt_flat, t_flat, z_ctx_c.reshape(-1, z_ctx_c.shape[-1])).reshape(N_SEEDS, LAT_LEN, 512)
            if z_ctx_u is not None:
                x0_u = gen_m.DiffMLPs.net(zt_flat, t_flat, z_ctx_u.reshape(-1, z_ctx_u.shape[-1])).reshape(N_SEEDS, LAT_LEN, 512)
                x0_hat = x0_u + cfg * (x0_c - x0_u)
            else:
                x0_hat = x0_c

        if step_size > 0.0 and st_tensor is not None:
            x0_var = x0_hat.detach().clone().requires_grad_(True)
            w = decode_fn(x0_var)
            nll = compute_oracle_nll(lik, w, st_tensor, geom_b, mode=mode)
            grad = torch.autograd.grad(nll, x0_var)[0]
            if torch.isfinite(grad).all():
                gn = grad.reshape(N_SEEDS, -1).norm(dim=-1).clamp_min(1e-8)
                corr = -step_size * grad / gn.view(N_SEEDS, 1, 1)
                x0_corr = (x0_var + corr).detach()
                n_corr += 1
                if record_trace and (t % 10 == 0 or t == n_steps - 1 or t == 0):
                    with torch.no_grad():
                        nll_after = float(compute_oracle_nll(lik, decode_fn(x0_corr), st_tensor, geom_b, mode=mode).item())
                    trace.append({
                        "t": t,
                        "nll_before": float(nll.item()),
                        "grad_norm": float(gn.mean().item()),
                        "corr_norm": float(corr.reshape(N_SEEDS, -1).norm(dim=-1).mean().item()),
                        "nll_after": nll_after,
                    })
                x0_hat = x0_corr

        # Exact DDPM posterior step q(z_{t-1} | z_t, x0_hat)
        ac_t = alphas_cumprod[t]
        ac_prev = alphas_cumprod_prev[t]
        beta_t = betas[t]
        alpha_t = 1.0 - beta_t
        coef1 = beta_t * ac_prev.sqrt() / (1.0 - ac_t).clamp_min(1e-8)
        coef2 = (1.0 - ac_prev) * alpha_t.sqrt() / (1.0 - ac_t).clamp_min(1e-8)
        mu = coef1 * x0_hat + coef2 * z_t
        if t > 0:
            post_var = beta_t * (1.0 - ac_prev) / (1.0 - ac_t).clamp_min(1e-8)
            noise = torch.randn(z_t.shape, device=device, generator=g_rng)
            z_t = mu + post_var.clamp_min(1e-20).sqrt() * noise
        else:
            z_t = mu

    with torch.no_grad():
        world_out = decode_fn(z_t)
    return z_t, world_out, trace, n_corr, n_steps


def eval_common_oracle(world, oracle_st, geom_2):
    """Strict common-oracle evaluation separating STICK, FREE, and airborne-only (state==0) swing."""
    B, T = world.shape[:2]
    device = world.device
    prev_st = torch.arange(7, device=device)[:, None]
    cur_st = torch.arange(7, device=device)[None, :]
    tmat = classify_contact_transitions(prev_st, cur_st).cpu().numpy()
    sup_ids = [1, 1, 1, 1, 1, 2, 2]

    w_np = world.detach().cpu().numpy()
    stick_v, free_v, air_swing_v = [], [], []
    root_spds, root_travels, wb_spds, jerks, cancels = [], [], [], [], []
    for i in range(B):
        wi = w_np[i]
        v = np.diff(wi, axis=0) * FPS
        rs = np.linalg.norm(v[:, 0, [0, 2]], axis=-1)
        root_spds.append(float(rs.mean()))
        root_travels.append(float((rs / FPS).sum()))
        wb_spds.append(float(np.linalg.norm(v, axis=-1).mean()))
        jrk = np.diff(wi[:, FEET_IDX], n=3, axis=0) * (FPS ** 3)
        jerks.append(float(np.linalg.norm(jrk, axis=-1).mean()))
        rn = float(np.linalg.norm(v[:, 0:1, [0, 2]], axis=-1).mean())
        ln = float(np.linalg.norm(v[:, FEET_IDX][:, :, [0, 2]] - v[:, 0:1, [0, 2]], axis=-1).mean())
        fn = float(np.linalg.norm(v[:, FEET_IDX][:, :, [0, 2]], axis=-1).mean())
        cancels.append(1.0 - fn / max(rn + ln, 1e-6))
        wt = torch.from_numpy(wi).to(device).unsqueeze(0)
        for side, (ai, ti_j) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
            pts = support_point_positions(wt[:, :, ai], wt[:, :, ti_j], geom_2[side:side+1])[0].cpu().numpy()
            s_seq = oracle_st[side]
            tc = tmat[s_seq[:-1], s_seq[1:]]
            for t in range(T - 1):
                sp = sup_ids[int(s_seq[t + 1])]
                spd_cm = float(np.linalg.norm((pts[t + 1, sp] - pts[t, sp])[[0, 2]]) * FPS * 100.0)
                if tc[t] == STICK:
                    stick_v.append(spd_cm)
                else:
                    free_v.append(spd_cm)
                if s_seq[t] == 0 and s_seq[t + 1] == 0:
                    air_swing_v.append(spd_cm / 100.0)

    sv = np.asarray(stick_v)
    return {
        "oracle_stick_cm_s": float(sv.mean()),
        "oracle_stick_q50_cm_s": float(np.median(sv)),
        "oracle_stick_q90_cm_s": float(np.quantile(sv, 0.90)),
        "oracle_stick_gt5": float((sv > 5.0).mean()),
        "oracle_stick_gt10": float((sv > 10.0).mean()),
        "oracle_stick_gt20": float((sv > 20.0).mean()),
        "oracle_free_cm_s": float(np.mean(free_v)),
        "airborne_swing_m_s": float(np.mean(air_swing_v)) if air_swing_v else 0.0,
        "root_speed_m_s": float(np.mean(root_spds)),
        "root_travel_m": float(np.mean(root_travels)),
        "whole_body_speed_m_s": float(np.mean(wb_spds)),
        "foot_jerk_m_s3": float(np.mean(jerks)),
        "cancellation_ratio": float(np.mean(cancels)),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    oracle_st = np.load(ORACLE_PATH)
    lik_blob = torch.load(P3_LIK_CKPT, map_location="cpu", weights_only=False)["state_dict"]
    lik = PhysicalObservationLikelihood().to(device).eval()
    lik.load_state_dict({k: lik_blob[k] for k in lik.state_dict().keys() if k in lik_blob}, strict=True)
    for p in lik.parameters():
        p.requires_grad_(False)

    geom_2 = torch.zeros(2, 6, device=device)
    geom_2[:, 0] = 0.05; geom_2[:, 1] = 0.05; geom_2[:, 2] = 0.12
    geom_b = geom_2.unsqueeze(0).expand(N_SEEDS, 2, 6).contiguous()
    st_oracle_b = torch.from_numpy(oracle_st).to(device).unsqueeze(0).expand(N_SEEDS, 2, T_FRAMES).contiguous()
    rng = np.random.default_rng(2026)
    st_shuf_b = torch.from_numpy(oracle_st[:, rng.permutation(T_FRAMES)]).to(device).unsqueeze(0).expand(N_SEEDS, 2, T_FRAMES).contiguous()

    nat_mean = torch.from_numpy(np.load(DATA_ROOT / "Mean.npy")[:67].astype(np.float32)).to(device)
    nat_std = torch.from_numpy(np.load(DATA_ROOT / "Std.npy")[:67].astype(np.float32)).to(device)
    nat_ae = AE_models["AE_Model"](input_width=67).to(device).eval()
    nat_ae.load_state_dict(torch.load(NAT_PRE_AE_CKPT, map_location="cpu", weights_only=False)["ae"], strict=True)
    nat_gen = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="text", prediction="xstart", contact_conditioning=True).to(device).eval()
    nat_gen.load_state_dict(torch.load(NAT_S2B_CKPT, map_location="cpu", weights_only=False)["ema_mardm"], strict=False)

    adapter = CAWDAdapter(CAWD_STATS, lam=0.10).to(device)
    cawd_ae = AE_models["AE_Model"](input_width=67).to(device).eval()
    cawd_ae.load_state_dict(torch.load(CAWD_AE_CKPT, map_location="cpu", weights_only=False)["ae"], strict=True)
    cawd_gen = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="text", prediction="xstart").to(device).eval()
    cawd_gen.load_state_dict(torch.load(CAWD_GEN_CKPT, map_location="cpu", weights_only=False)["ema_mardm"], strict=True)

    def make_dec(ae, is_cawd):
        ll = torch.full((N_SEEDS,), LAT_LEN, device=device, dtype=torch.long)
        fl = torch.full((N_SEEDS,), T_FRAMES, device=device, dtype=torch.long)
        def _dec(z):
            if z.shape[-1] == 512 and z.shape[1] != 512:
                z = z.transpose(1, 2)
            d = ae.decode_for_valid_lengths(z, ll)
            if d.shape[-1] != 67 and d.shape[1] == 67:
                d = d.transpose(1, 2)
            return adapter.decode_cawd_norm_to_world_joints(d, fl) if is_cawd else recover_from_ric(d * nat_std + nat_mean, 22)
        return _dec

    results = {}
    traces = {}
    for rep_name, gen_m, ae_m, is_cawd in (("native_S2B", nat_gen, nat_ae, False), ("cawd_ArmA", cawd_gen, cawd_ae, True)):
        dec_fn = make_dec(ae_m, is_cawd)
        results[rep_name] = {}
        for cfg in (1.0, 4.5):
            print(f"\n=== {rep_name} CFG={cfg} ===", flush=True)
            cfg_res = {}
            for aname, st_b, mode, step_sz, rec in (
                ("B_sync_uncond", None, "full", 0.0, False),
                ("D_rev_oracle", st_oracle_b, "full", 0.15, True),
                ("E_rev_shuffled", st_shuf_b, "full", 0.15, False),
                ("F_rev_oracle_vel", st_oracle_b, "vel_only", 0.15, False),
            ):
                _, w_out, tr, n_corr, n_steps = synchronized_reverse_ddpm(
                    gen_m, dec_fn, lik, st_b, geom_b, cfg, device,
                    mode=mode, step_size=step_sz, seed=3407, record_trace=rec,
                )
                ev = eval_common_oracle(w_out, oracle_st, geom_2)
                ev["n_corrections"] = n_corr
                ev["n_diff_steps"] = n_steps
                cfg_res[aname] = ev
                if rec:
                    traces[f"{rep_name}_cfg{cfg}_{aname}"] = tr
                print(f"  {aname:18s}: o_stick={ev['oracle_stick_cm_s']:5.2f} cm/s | root={ev['root_speed_m_s']:.3f} | "
                      f"air_sw={ev['airborne_swing_m_s']:.3f} | wb={ev['whole_body_speed_m_s']:.3f} | corr={n_corr}/{n_steps}", flush=True)
            results[rep_name][f"cfg{cfg}"] = cfg_res

    (OUT_DIR / "reverse_results.json").write_text(json.dumps(results, indent=2) + "\n")
    (OUT_DIR / "reverse_trace.json").write_text(json.dumps(traces, indent=2) + "\n")
    print("\n=== ACTUAL ORACLE-GUIDED REVERSE DIFFUSION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
