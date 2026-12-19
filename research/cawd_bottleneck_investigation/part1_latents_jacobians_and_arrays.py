"""Part 1: Generated-array diagnostics, AE latent Jacobians/entanglement, latent distributions, and padding denoising impact."""

import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.MARDM import MARDM_models
from utils.cawd_adapter import CAWDAdapter
from utils.motion_process import recover_from_ric

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
CAWD_AE_CKPT = Path("/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt")
NAT10K_AE_CKPT = Path("/disk4/jaehoon/bwdr_phase_sep_ae_20261219/E_native_step10000.pt")
NAT_PRE_AE_CKPT = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
CAWD_MARDM_CKPT = Path("/disk4/jaehoon/cawd_mardm_baseline_20261219/cawd_mardm_step003000.pt")
CAWD_STATS = ROOT / "research" / "cawd_ae" / "results" / "cawd_stats.npz"
OUT_DIR = ROOT / "research" / "cawd_bottleneck_investigation" / "results"
FPS = 20.0
FEET_IDX = [7, 8, 10, 11]


def analyze_generated_arrays():
    base = ROOT / "research" / "cawd_mardm_baseline" / "results"
    out = {}
    for name in ("cawd_mardm_gen_cfg1.0.npz", "cawd_mardm_gen_cfg4.5.npz",
                 "cawd_mardm_raw_gen_cfg1.0.npz", "cawd_mardm_raw_gen_cfg4.5.npz"):
        p = base / name
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=False)
        per_m_ng, per_m_root, per_m_cancel = [], [], []
        for i, L in enumerate(z["lengths"]):
            L = int(L)
            w = recover_from_ric(torch.from_numpy(z["ric"][i, :L]), 22).numpy()
            v = np.diff(w, axis=0) * FPS
            f_xz_vel = v[:, FEET_IDX][:, :, [0, 2]]
            f_xz_spd = np.linalg.norm(f_xz_vel, axis=-1) * 100.0
            f_y = np.minimum(w[:-1, FEET_IDX, 1], w[1:, FEET_IDX, 1])
            ng = f_xz_spd[f_y < 0.08]
            rv = v[:, 0:1, [0, 2]]
            rn = np.linalg.norm(rv, axis=-1).mean()
            ln = np.linalg.norm(f_xz_vel - rv, axis=-1).mean()
            fn = np.linalg.norm(f_xz_vel, axis=-1).mean()
            per_m_ng.append(float(ng.mean()) if ng.size else float("nan"))
            per_m_root.append(float(rn))
            per_m_cancel.append(float(1.0 - fn / max(rn + ln, 1e-8)))
        arr_ng = np.array(per_m_ng)
        arr_ng = arr_ng[np.isfinite(arr_ng)]
        top_k = max(1, int(np.ceil(0.10 * len(arr_ng))))
        idx_t = np.argsort(arr_ng)[-top_k:]
        out[name] = {
            "n_motions": int(len(arr_ng)),
            "ng_per_motion_mean": float(arr_ng.mean()),
            "ng_per_motion_sd": float(arr_ng.std()),
            "ng_q10_q50_q90": [float(np.quantile(arr_ng, q)) for q in (0.1, 0.5, 0.9)],
            "ng_mean_without_top10pct": float(np.delete(arr_ng, idx_t).mean()),
            "top10pct_mean": float(arr_ng[idx_t].mean()),
            "ng_over_root_ratio_mean": float(np.mean(arr_ng / (np.array(per_m_root) * 100.0 + 1e-6))),
            "cancellation_mean": float(np.mean(per_m_cancel)),
        }
    return out


def latent_distribution_stats(latents_list: list):
    all_tok = np.concatenate([z.transpose(1, 0) for z in latents_list], axis=0)  # [N_tok, 512]
    std = all_tok.std(axis=0)
    mean = all_tok.mean(axis=0)
    centered = all_tok - mean[None]
    # Covariance eigenvalues via SVD on centered sample (subsample if large)
    sub = centered[: min(len(centered), 2000)]
    sv = np.linalg.svd(sub, compute_uv=False)
    eig = (sv ** 2) / max(len(sub) - 1, 1)
    p = eig / max(eig.sum(), 1e-12)
    eff_dim = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    part_ratio = float((eig.sum() ** 2) / max((eig ** 2).sum(), 1e-12))

    # Lag-1 autocorrelation & terminal-token shift
    ac_num, ac_den = 0.0, 0.0
    int_toks, term_toks = [], []
    for z in latents_list:
        zt = z.transpose(1, 0) - mean[None]
        if len(zt) > 2:
            ac_num += float(np.sum(zt[:-1] * zt[1:]))
            ac_den += float(np.sum(zt[:-1] ** 2))
            int_toks.append(zt[:-1])
            term_toks.append(zt[-1:])
    int_a = np.concatenate(int_toks, axis=0)
    term_a = np.concatenate(term_toks, axis=0)
    kurt = float(np.mean(((all_tok - mean[None]) / np.maximum(std[None], 1e-6)) ** 4))
    gt3s = float(np.mean(np.abs((all_tok - mean[None]) / np.maximum(std[None], 1e-6)) > 3.0))

    return {
        "n_tokens": int(len(all_tok)),
        "mean_abs_mean": float(np.mean(np.abs(mean))),
        "std_min_med_max": [float(std.min()), float(np.median(std)), float(std.max())],
        "effective_dim_entropy": eff_dim,
        "participation_ratio": part_ratio,
        "anisotropy_eig_max_over_p10": float(eig[0] / max(np.quantile(eig, 0.10), 1e-12)),
        "lag1_autocorr": float(ac_num / max(ac_den, 1e-12)),
        "kurtosis_mean": kurt,
        "outlier_gt3sigma_frac": gt3s,
        "terminal_mean_shift_norm": float(np.linalg.norm(term_a.mean(axis=0) - int_a.mean(axis=0))),
        "terminal_over_interior_std_ratio": float(term_a.std() / max(int_a.std(), 1e-8)),
    }


def latent_jacobian_analysis(ae, decode_fn, latents_t, device):
    """Measure latent-space alignment between root vel & rel foot vel, cross-token coupling, and Jacobian sensitivity."""
    ae.eval()
    cos_root_rel, cos_root_world, cross_tok_ratios = [], [], []
    sens_root, sens_foot = [], []
    for z0 in latents_t[:12]:
        z = z0.unsqueeze(0).detach().clone().requires_grad_(True)
        N = z.shape[-1]
        w = decode_fn(z)  # [1, T, 22, 3]
        T = w.shape[1]
        mid_t = T // 2
        mid_tok = mid_t // 4
        v_root = (w[0, mid_t + 1, 0, 0] - w[0, mid_t, 0, 0]) * FPS
        v_foot = (w[0, mid_t + 1, 7, 0] - w[0, mid_t, 7, 0]) * FPS
        v_rel = v_foot - v_root

        g_root = torch.autograd.grad(v_root, z, retain_graph=True)[0][0]  # [512, N]
        g_foot = torch.autograd.grad(v_foot, z, retain_graph=True)[0][0]
        g_rel = torch.autograd.grad(v_rel, z)[0][0]

        nr = float(torch.linalg.norm(g_root).item())
        nf = float(torch.linalg.norm(g_foot).item())
        nrel = float(torch.linalg.norm(g_rel).item())
        sens_root.append(nr)
        sens_foot.append(nf)
        cos_root_rel.append(float(torch.sum(g_root * g_rel).item() / max(nr * nrel, 1e-12)))
        cos_root_world.append(float(torch.sum(g_root * g_foot).item() / max(nr * nf, 1e-12)))

        tok_norms = torch.linalg.norm(g_foot, dim=0)  # [N]
        diag_n = float(tok_norms[mid_tok].item())
        off_n = float(torch.sqrt(torch.sum(tok_norms ** 2) - tok_norms[mid_tok] ** 2).item())
        cross_tok_ratios.append(off_n / max(diag_n, 1e-12))

    return {
        "n_samples": len(sens_root),
        "root_vel_latent_grad_norm_mean": float(np.mean(sens_root)),
        "foot_vel_latent_grad_norm_mean": float(np.mean(sens_foot)),
        "cos_grad_root_vs_rel_foot": float(np.mean(cos_root_rel)),
        "cos_grad_root_vs_world_foot": float(np.mean(cos_root_world)),
        "cross_token_offdiag_over_diag_foot_vel": float(np.mean(cross_tok_ratios)),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("1. Analyzing existing generated arrays...", flush=True)
    gen_array_diag = analyze_generated_arrays()

    print("2. Loading 64 recorded val motions & frozen AEs...", flush=True)
    val_ids = [l.strip() for l in (DATA_ROOT / "val.txt").read_text().splitlines() if l.strip()]
    motions = []
    for mid in val_ids:
        p = DATA_ROOT / "new_joint_vecs" / f"{mid}.npy"
        if not p.exists():
            continue
        arr = np.load(p)[:, :67].astype(np.float32)
        T = (min(arr.shape[0], 196) // 4) * 4
        if T >= 40:
            motions.append((mid, arr[:T], T))
        if len(motions) >= 64:
            break

    adapter = CAWDAdapter(CAWD_STATS, lam=0.10).to(device)
    nat_mean = torch.from_numpy(np.load(DATA_ROOT / "Mean.npy")[:67].astype(np.float32)).to(device)
    nat_std = torch.from_numpy(np.load(DATA_ROOT / "Std.npy")[:67].astype(np.float32)).to(device)

    ae_configs = [
        ("F_cawd_10k", CAWD_AE_CKPT, True),
        ("E_native_10k", NAT10K_AE_CKPT, False),
        ("Ref_pretrained_native", NAT_PRE_AE_CKPT, False),
    ]
    latent_dists = {}
    jacobian_diag = {}

    for name, ckpt_p, is_cawd in ae_configs:
        print(f"3. Latent distribution & Jacobian for {name}...", flush=True)
        ae = AE_models["AE_Model"](input_width=67).to(device).eval()
        blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        ae.load_state_dict(blob["ae"], strict=True)
        for p in ae.parameters():
            p.requires_grad_(False)

        lats_np, lats_t = [], []
        with torch.no_grad():
            for _, raw_np, T in motions:
                raw_t = torch.from_numpy(raw_np).unsqueeze(0).to(device)
                if is_cawd:
                    x_n = adapter.encode_ric_to_cawd_norm(raw_t, lengths=torch.tensor([T], device=device))
                else:
                    x_n = (raw_t - nat_mean) / nat_std
                z = ae.encode(x_n)[0]
                lats_np.append(z.cpu().numpy())
                lats_t.append(z)

        latent_dists[name] = latent_distribution_stats(lats_np)
        if is_cawd:
            dec_fn = lambda z: adapter.decode_cawd_norm_to_world_joints(ae.decode(z))
        else:
            dec_fn = lambda z: recover_from_ric(ae.decode(z) * nat_std + nat_mean, 22)
        jacobian_diag[name] = latent_jacobian_analysis(ae, dec_fn, lats_t, device)

    # 4. Section 8: Does padded encoding materially change frozen CAWD-MARDM denoiser error?
    print("4. Checking padding impact on frozen CAWD-MARDM denoiser...", flush=True)
    ae_c = AE_models["AE_Model"](input_width=67).to(device).eval()
    ae_c.load_state_dict(torch.load(CAWD_AE_CKPT, map_location="cpu", weights_only=False)["ae"], strict=True)
    mardm = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="text", prediction="xstart").to(device).eval()
    mardm.load_state_dict(torch.load(CAWD_MARDM_CKPT, map_location="cpu", weights_only=False)["mardm"], strict=True)

    pad_loss_u, pad_loss_p = [], []
    with torch.no_grad():
        for _, raw_np, T in motions[:16]:
            if T >= 188:
                continue
            raw_t = torch.from_numpy(raw_np).unsqueeze(0).to(device)
            lens = torch.tensor([T], device=device)
            zu = ae_c.encode(adapter.encode_ric_to_cawd_norm(raw_t, lengths=lens))
            raw_p = torch.zeros((1, 196, 67), device=device)
            raw_p[0, :T] = raw_t[0]
            zp = ae_c.encode(adapter.encode_ric_to_cawd_norm(raw_p, lengths=lens))[:, :, : T // 4]
            ll = torch.tensor([T // 4], device=device)
            torch.manual_seed(1234)
            lu = float(mardm.forward_loss(zu, ["a person moves"], ll).item())
            torch.manual_seed(1234)
            lp = float(mardm.forward_loss(zp, ["a person moves"], ll).item())
            pad_loss_u.append(lu)
            pad_loss_p.append(lp)

    out = {
        "generated_array_diagnostics": gen_array_diag,
        "latent_distributions": latent_dists,
        "latent_jacobians": jacobian_diag,
        "padding_denoiser_loss": {
            "n_motions": len(pad_loss_u),
            "unpadded_loss_mean": float(np.mean(pad_loss_u)),
            "padded_loss_mean": float(np.mean(pad_loss_p)),
            "abs_diff_mean": float(np.mean(np.abs(np.array(pad_loss_p) - np.array(pad_loss_u)))),
        },
    }
    (OUT_DIR / "part1_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
