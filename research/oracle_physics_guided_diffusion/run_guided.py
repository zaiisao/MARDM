"""Oracle-State Physics-Guided Diffusion / Latent Refinement Experiment.

Applies exact frozen P3 PhysicalObservationLikelihood gradients directly to assembled
generated latent sequences `z` (through the frozen differentiable AE decoder) using
FIXED manually specified oracle contact states — NO contact adapter, NO training.

Prompt: "A person walks forward." (5s = 100 frames @ 20 fps, 16 matched seeds).
Arms (evaluated against the SAME manual walking oracle states):
  A: Unmodified generation (alpha=0)
  B: Physics-guided with learned P3 prior states
  C: Physics-guided with manual periodic walking oracle (full height+pitch+vel NLL)
  D: Physics-guided with temporally shuffled oracle (full NLL)
  E: Physics-guided with manual periodic walking oracle (velocity-only NLL)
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

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
NAT_PRE_AE_CKPT = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
NAT_S2B_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar")
CAWD_AE_CKPT = Path("/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt")
CAWD_GEN_CKPT = Path("/disk4/jaehoon/cawd_physics_informed_20261219/arm_A/step_3000.pt")
CAWD_STATS = ROOT / "research" / "cawd_ae" / "results" / "cawd_stats.npz"
P3_LIK_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt")
PRIOR_CKPT = Path("/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/eq129_p3_adaptation_v2/geometry_contact_prior_best.pt")
OUT_DIR = ROOT / "research" / "oracle_physics_guided_diffusion" / "results"

LEFT_ANKLE, LEFT_TOE = 7, 10
RIGHT_ANKLE, RIGHT_TOE = 8, 11
FEET_IDX = [7, 8, 10, 11]
UPPER_IDX = list(range(12, 22))
T_FRAMES = 100
LAT_LEN = 25
N_SEEDS = 16
PROMPT = "A person walks forward."


def build_manual_walking_oracle(T=T_FRAMES):
    """Build physically plausible periodic 5s walking contact sequence (20 fps).

    Gait cycle = 24 frames (1.2s): ~60% stance (flat=1, toe-off=5), ~40% swing (air=0),
    with realistic double-support intervals (~10% per step).
    """
    st = np.zeros((2, T), dtype=np.int64)
    cycle = 24
    for t in range(T):
        ph_l = t % cycle
        ph_r = (t + cycle // 2) % cycle
        # Left foot
        if ph_l < 12:
            st[0, t] = 1  # flat planted stance (STICK)
        elif ph_l < 14:
            st[0, t] = 5  # toe-off push
        else:
            st[0, t] = 0  # airborne swing (FREE)
        # Right foot (180 deg out of phase)
        if ph_r < 12:
            st[1, t] = 1
        elif ph_r < 14:
            st[1, t] = 5
        else:
            st[1, t] = 0
    return st


class SavedMLPPrior(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(524, 256), torch.nn.GELU(),
            torch.nn.Linear(256, 256), torch.nn.GELU(),
        )
        self.initial = torch.nn.Linear(256, 14)
        self.transition = torch.nn.Linear(256, 98)

    def forward(self, text_1, geom_2, frames):
        h = self.trunk(torch.cat([text_1.view(1, 512), geom_2.reshape(1, 12)], dim=-1))
        init_lp = torch.log_softmax(self.initial(h).view(2, 7), dim=-1)
        edge_1 = torch.log_softmax(self.transition(h).view(2, 1, 7, 7), dim=-1)
        return init_lp, edge_1.expand(2, frames - 1, 7, 7)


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
        s = st_tensor[:, side]  # [B, T]
        fn = -f_ll[bi, ti, s].mean()
        vn = -e_ll[bi, tei, s[:, :-1], s[:, 1:]].mean()
        total = total + (vn if mode == "vel_only" else (fn + vn))
    return 0.5 * total


def guide_latents(z_init, decode_fn, lik, st_tensor, geom_b, mode="full", n_steps=10, step_size=0.05):
    """Iterative gradient correction on assembled latent sequence `z` with fixed oracle states."""
    z = z_init.detach().clone()
    nll_before = None
    for s in range(n_steps):
        z.requires_grad_(True)
        w = decode_fn(z)
        nll = compute_oracle_nll(lik, w, st_tensor, geom_b, mode=mode)
        if s == 0:
            nll_before = float(nll.item())
        g = torch.autograd.grad(nll, z)[0]
        if not torch.isfinite(g).all():
            break
        # Normalize per-sample gradient for stable step control
        gn = g.reshape(g.shape[0], -1).norm(dim=-1).clamp_min(1e-8).view(-1, 1, 1)
        z = (z - step_size * g / gn).detach()
    with torch.no_grad():
        w_out = decode_fn(z)
        nll_after = float(compute_oracle_nll(lik, w_out, st_tensor, geom_b, mode=mode).item())
    return z, w_out, nll_before, nll_after


def evaluate_against_common_oracle(world, oracle_st, geom_2):
    """Evaluate all arms against the EXACT SAME manual walking oracle states."""
    B, T = world.shape[:2]
    device = world.device
    prev_st = torch.arange(7, device=device)[:, None]
    cur_st = torch.arange(7, device=device)[None, :]
    tmat = classify_contact_transitions(prev_st, cur_st).cpu().numpy()
    sup_ids = [1, 1, 1, 1, 1, 2, 2]

    w_np = world.detach().cpu().numpy()
    stick_v, free_v = [], []
    root_spds, root_travels, swing_spds, wb_spds, jerks, cancels = [], [], [], [], [], []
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

        sw_local = []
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
                    sw_local.append(spd_cm / 100.0)
        if sw_local:
            swing_spds.append(float(np.mean(sw_local)))

    sv = np.asarray(stick_v)
    return {
        "oracle_stick_cm_s": float(sv.mean()),
        "oracle_stick_q50_cm_s": float(np.median(sv)),
        "oracle_stick_q90_cm_s": float(np.quantile(sv, 0.90)),
        "oracle_stick_gt5": float((sv > 5.0).mean()),
        "oracle_stick_gt10": float((sv > 10.0).mean()),
        "oracle_stick_gt20": float((sv > 20.0).mean()),
        "oracle_free_cm_s": float(np.mean(free_v)),
        "root_speed_m_s": float(np.mean(root_spds)),
        "root_travel_m": float(np.mean(root_travels)),
        "swing_foot_speed_m_s": float(np.mean(swing_spds)),
        "whole_body_speed_m_s": float(np.mean(wb_spds)),
        "foot_jerk_m_s3": float(np.mean(jerks)),
        "cancellation_ratio": float(np.mean(cancels)),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    oracle_st = build_manual_walking_oracle(T_FRAMES)
    np.save(OUT_DIR / "manual_walking_oracle_states.npy", oracle_st)

    # Load frozen P3 likelihood & prior
    lik_blob = torch.load(P3_LIK_CKPT, map_location="cpu", weights_only=False)["state_dict"]
    lik = PhysicalObservationLikelihood().to(device).eval()
    lik.load_state_dict({k: lik_blob[k] for k in lik.state_dict().keys() if k in lik_blob}, strict=True)
    for p in lik.parameters():
        p.requires_grad_(False)

    prior = SavedMLPPrior().to(device).eval()
    prior.load_state_dict(torch.load(PRIOR_CKPT, map_location="cpu", weights_only=False)["prior"], strict=True)
    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()

    geom_2 = torch.zeros(2, 6, device=device)
    geom_2[:, 0] = 0.05; geom_2[:, 1] = 0.05; geom_2[:, 2] = 0.12
    geom_b = geom_2.unsqueeze(0).expand(N_SEEDS, 2, 6).contiguous()

    # Precompute contact state tensors [N_SEEDS, 2, T_FRAMES]
    st_oracle_b = torch.from_numpy(oracle_st).to(device).unsqueeze(0).expand(N_SEEDS, 2, T_FRAMES).contiguous()
    rng = np.random.default_rng(2026)
    st_shuf_b = torch.from_numpy(oracle_st[:, rng.permutation(T_FRAMES)]).to(device).unsqueeze(0).expand(N_SEEDS, 2, T_FRAMES).contiguous()
    with torch.no_grad():
        t_emb = clip_model.encode_text(clip.tokenize([PROMPT], truncate=True).to(device)).float()
        init_lp, edge_lp = prior(t_emb, geom_2, T_FRAMES)
        p0, pe = init_lp.exp(), edge_lp.exp()
    gen = torch.Generator(device=device); gen.manual_seed(3407)
    st_prior_b = torch.zeros(N_SEEDS, 2, T_FRAMES, dtype=torch.long, device=device)
    for i in range(N_SEEDS):
        for s in range(2):
            cur = int(torch.multinomial(p0[s], 1, generator=gen).item())
            st_prior_b[i, s, 0] = cur
            for t in range(T_FRAMES - 1):
                cur = int(torch.multinomial(pe[s, t, cur], 1, generator=gen).item())
                st_prior_b[i, s, t + 1] = cur

    # Load Native and CAWD models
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
            d = ae.decode_for_valid_lengths(z, ll)
            if d.shape[-1] != 67 and d.shape[1] == 67:
                d = d.transpose(1, 2)
            return adapter.decode_cawd_norm_to_world_joints(d, fl) if is_cawd else recover_from_ric(d * nat_std + nat_mean, 22)
        return _dec

    all_res = {}
    for rep_name, gen_m, ae_m, is_cawd in (("native_S2B", nat_gen, nat_ae, False), ("cawd_ArmA", cawd_gen, cawd_ae, True)):
        dec_fn = make_dec(ae_m, is_cawd)
        all_res[rep_name] = {}
        for cfg in (1.0, 4.5):
            print(f"\n=== {rep_name} CFG={cfg} ===", flush=True)
            random.seed(3407); np.random.seed(3407); torch.manual_seed(3407); torch.cuda.manual_seed_all(3407)
            caps = [PROMPT] * N_SEEDS
            ll = torch.full((N_SEEDS,), LAT_LEN, device=device, dtype=torch.long)
            with torch.no_grad():
                z0 = gen_m.generate(caps, ll, timesteps=18, cond_scale=cfg, temperature=1.0)
                w0 = dec_fn(z0)

            arms_spec = [
                ("A_native", None, "full", 0.0),
                ("B_prior_guided", st_prior_b, "full", 0.5),
                ("C_oracle_guided", st_oracle_b, "full", 0.5),
                ("D_shuffled_guided", st_shuf_b, "full", 0.5),
                ("E_oracle_vel_only", st_oracle_b, "vel_only", 0.5),
            ]
            cfg_res = {}
            for aname, st_b, mode, step_sz in arms_spec:
                if st_b is None:
                    w_fin, nb, na = w0, None, None
                else:
                    _, w_fin, nb, na = guide_latents(z0, dec_fn, lik, st_b, geom_b, mode=mode, n_steps=10, step_size=step_sz)
                ev = evaluate_against_common_oracle(w_fin, oracle_st, geom_2)
                ev["nll_before"] = nb; ev["nll_after"] = na
                cfg_res[aname] = ev
                print(f"  {aname:18s}: o_stick={ev['oracle_stick_cm_s']:5.2f} cm/s | root={ev['root_speed_m_s']:.3f} | "
                      f"swing={ev['swing_foot_speed_m_s']:.3f} | wb={ev['whole_body_speed_m_s']:.3f} | "
                      f"cancel={ev['cancellation_ratio']:.3f}", flush=True)
            all_res[rep_name][f"cfg{cfg}"] = cfg_res

    (OUT_DIR / "guided_results.json").write_text(json.dumps(all_res, indent=2) + "\n")
    print("\n=== ORACLE PHYSICS-GUIDED DIFFUSION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
