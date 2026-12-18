"""Task 2: Frozen-checkpoint gradient & distribution study on PIDM-ME Darcy."""
import json
import math
import sys
import types
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import wasserstein_distance

PIDM_ROOT = Path("/home/sogang/jaehoon/PhysicsInformedDiffusionModels")
EXT_DIR = Path("/disk4/jaehoon/pidm_darcy_20261219")
sys.path.insert(0, str(EXT_DIR / "pydeps"))
sys.path.insert(0, str(PIDM_ROOT))
sys.modules.setdefault("src.residuals_mechanics_K", types.ModuleType("src.residuals_mechanics_K"))

from src.data_utils import Dataset
from src.denoising_utils import DenoisingDiffusion, extract, load_model
from src.residuals_darcy import ResidualsDarcy
from src.unet_model import Unet3D

OUT_DIR = Path(__file__).resolve().parent / "results"
TIMESTEPS = [0, 9, 19, 39, 59, 79, 99]
SEED = 20261219
N_SAMPLES = 32


def smooth_perturbation(shape, device, generator):
    """Generate unit-variance spatially smooth 2D perturbation (kernel 5x5 average)."""
    z = torch.randn(shape, device=device, generator=generator)
    # 2D box blur with reflect padding, then re-normalize to unit std
    pad = F.pad(z, (2, 2, 2, 2), mode="reflect")
    sm = F.avg_pool2d(pad, kernel_size=5, stride=1)
    sm = sm / sm.std(unbiased=False).clamp(min=1e-6)
    return sm


def flat_grad(grads, params):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1).float() for g, p in zip(grads, params)])


def split_layer_indices(model):
    """Map parameter index ranges to early/mid/late Unet3D groups."""
    groups = {"early_enc": [], "mid_bottleneck": [], "late_dec": []}
    offset = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n = p.numel()
        if name.startswith("init_conv") or name.startswith("downs.0") or name.startswith("downs.1"):
            groups["early_enc"].append((offset, offset + n))
        elif name.startswith("downs.2") or name.startswith("mid_"):
            groups["mid_bottleneck"].append((offset, offset + n))
        else:
            groups["late_dec"].append((offset, offset + n))
        offset += n
    return groups


def layer_cosines(g1, g2, groups):
    out = {}
    for gname, spans in groups.items():
        v1 = torch.cat([g1[a:b] for a, b in spans])
        v2 = torch.cat([g2[a:b] for a, b in spans])
        n1, n2 = v1.norm(), v2.norm()
        out[gname] = float(F.cosine_similarity(v1, v2, dim=0).item()) if n1 > 0 and n2 > 0 else 0.0
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt_dir = EXT_DIR / "trained_models/darcy/PIDM-ME/model"
    cfg = yaml.safe_load((ckpt_dir / "model.yaml").read_text())
    diff_steps = int(cfg["diff_steps"])
    c_res = float(cfg["c_residual"])
    c_data = float(cfg["c_data"])

    ds_valid = Dataset(
        (str(EXT_DIR / "data/darcy/valid/p_data.csv"), str(EXT_DIR / "data/darcy/valid/K_data.csv")),
        use_double=False,
    )
    # Split 32 into 16 train-proxy / 16 held-out reverse-process evaluation
    x0_all = ds_valid.data[:N_SAMPLES].to(device)
    x0_tr = x0_all[:16]
    x0_ho = x0_all[16:32]

    diff_utils = DenoisingDiffusion(diff_steps, device, residual_grad_guidance=False)
    model = Unet3D(dim=32, channels=2, sigmoid_last_channel=False).to(device)
    load_model(ckpt_dir / "checkpoint_300000.pt", model)
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    layer_groups = split_layer_indices(model)

    res_helper = ResidualsDarcy(
        model=model, fd_acc=2, pixels_per_dim=64, pixels_at_boundary=True,
        reverse_d1=True, device=device, bcs="none", domain_length=1.0,
    )

    # Generate 32 full reverse trajectories (16 for D_tr, 16 for D_heldout)
    torch.manual_seed(SEED)
    with torch.no_grad():
        x_seq, _ = diff_utils.p_sample_loop(
            None, x0_all.shape, save_output=True, surpress_noise=True,
            use_dynamic_threshold=False, residual_func=res_helper, eval_residuals=False, M_correction=0, N_correction=0,
        )
    # Full generated PDE residual distribution for Wasserstein & ratio reference
    with torch.no_grad():
        res_full = res_helper.compute_residual(x_seq[-1].to(device), pass_through=True)["residual"][:, :, 0].reshape(-1).cpu().numpy()
    full_sd = float(res_full.std(ddof=0))
    full_rms = float(np.sqrt(np.mean(res_full * res_full)))

    # Small differentiable end-to-end sampling trajectory gradient (last 5 steps t=4..0 on 4 held-out noise draws)
    torch.manual_seed(SEED + 123)
    cur_e2e = x_seq[diff_steps - 5][:4].to(device).detach()  # state entering t=4
    for step_t in reversed(range(5)):
        t_vec = torch.full((4,), step_t, device=device, dtype=torch.long)
        x0_p = model(cur_e2e, t_vec, None)
        if step_t == 0:
            cur_e2e = x0_p
        else:
            mean_t = (
                extract(diff_utils.diff_dict["posterior_mean_coef1"], t_vec, cur_e2e) * x0_p
                + extract(diff_utils.diff_dict["posterior_mean_coef2"], t_vec, cur_e2e) * cur_e2e
            )
            var_t = extract(diff_utils.diff_dict["posterior_variance_clipped"], t_vec, cur_e2e)
            cur_e2e = mean_t + var_t.sqrt() * torch.randn_like(cur_e2e)
    res_e2e = res_helper.compute_residual(cur_e2e, pass_through=True)["residual"]
    loss_e2e = (res_e2e ** 2).mean()
    g_e2e = flat_grad(torch.autograd.grad(loss_e2e, params, allow_unused=True), params)

    gen = torch.Generator(device=device).manual_seed(SEED + 41017)
    fwd_noise = torch.randn(x0_tr.shape, device=device, generator=gen)
    pert_b = smooth_perturbation(x0_tr.shape, device, gen)
    pert_c = smooth_perturbation(x0_tr.shape, device, gen)

    # Conditions: A (sigma_pert=0.0), B (sigma_pert=0.35), C (sigma_pert=1.25), D (reverse trajectory)
    cond_specs = [
        ("A_orig", 0.0),
        ("B_mod_mismatch", 0.35),
        ("C_sev_mismatch", 1.25),
        ("D_rev_traj", None),
    ]

    results = {
        "intervention": {
            "type": "spatially_smoothed_clean_field_perturbation_on_physics_branch",
            "B_sigma_pert": 0.35,
            "C_sigma_pert": 1.25,
            "kernel": "5x5_box_blur_reflect_unit_std",
        },
        "full_gen_reference": {"pde_sd": full_sd, "pde_rms": full_rms, "n_obs": int(len(res_full))},
        "by_timestep": {},
    }

    for t in TIMESTEPS:
        t_vec = torch.full((16,), t, device=device, dtype=torch.long)
        var_t = extract(diff_utils.diff_dict["posterior_variance_clipped"], t_vec, x0_tr)

        # Held-out reverse-process energy & gradient for directional derivative evaluation
        x_ho_rev = x_seq[diff_steps - 1 - t][16:32].to(device).detach()
        x0_ho_pred = model(x_ho_rev, t_vec, None)
        res_ho = res_helper.compute_residual(x0_ho_pred, pass_through=True)["residual"]
        energy_ho = (res_ho ** 2).mean()
        g_ho_energy = flat_grad(torch.autograd.grad(energy_ho, params, allow_unused=True), params)

        # Native data loss gradient on x0_tr at timestep t
        xt_a = diff_utils.q_sample(
            x0_tr, t_vec,
            diff_utils.diff_dict["alphas_bar_sqrt"], diff_utils.diff_dict["one_minus_alphas_bar_sqrt"],
            noise=fwd_noise,
        )
        x0_a_pred = model(xt_a, t_vec, None)
        p2_w = extract(diff_utils.diff_dict["p2_loss_weight"], t_vec, torch.ones((16, 1), device=device))
        data_loss_t = c_data * ((x0_a_pred - x0_tr).square().mean(dim=(1, 2, 3), keepdim=True).squeeze(-1).squeeze(-1) * p2_w).mean()
        g_data = flat_grad(torch.autograd.grad(data_loss_t, params, allow_unused=True), params)

        # Compute condition gradients (D first so we can measure cosines against D)
        cond_grads = {}
        cond_stats = {}
        for cname, sig_p in cond_specs:
            if sig_p is None:
                xt_in = x_seq[diff_steps - 1 - t][:16].to(device).detach()
            else:
                x0_pert = x0_tr + sig_p * (pert_b if cname == "B_mod_mismatch" else pert_c)
                xt_in = diff_utils.q_sample(
                    x0_pert, t_vec,
                    diff_utils.diff_dict["alphas_bar_sqrt"], diff_utils.diff_dict["one_minus_alphas_bar_sqrt"],
                    noise=fwd_noise,
                )
            x0_hat = model(xt_in, t_vec, None)
            res_c = res_helper.compute_residual(x0_hat, pass_through=True)["residual"]
            # PIDM Gaussian NLL loss (mean over batch, summed/averaged consistently with denoising_utils.py)
            nll_c = c_res * (-diff_utils.gaussian_log_likelihood(torch.zeros_like(res_c), means=res_c, variance=var_t[:, :, 0])).mean()
            g_c = flat_grad(torch.autograd.grad(nll_c, params, allow_unused=True), params)
            cond_grads[cname] = g_c

            pde_np = res_c[:, :, 0].detach().cpu().numpy().reshape(-1).astype(np.float64)
            sd_c = float(pde_np.std(ddof=0))
            rms_c = float(np.sqrt(np.mean(pde_np * pde_np)))
            cond_stats[cname] = {
                "pde_mean": float(pde_np.mean()),
                "pde_sd": sd_c,
                "pde_rms": rms_c,
                "pde_q05": float(np.quantile(pde_np, 0.05)),
                "pde_q50": float(np.quantile(pde_np, 0.50)),
                "pde_q95": float(np.quantile(pde_np, 0.95)),
                "tail_abs_gt_1": float(np.mean(np.abs(pde_np) > 1.0)),
                "gen_over_proxy_sd_ratio": full_sd / max(sd_c, 1e-12),
                "gen_over_proxy_second_moment_ratio": (full_rms ** 2) / max(rms_c ** 2, 1e-12),
                "wasserstein_to_full_gen": float(wasserstein_distance(pde_np, res_full)),
                "grad_norm": float(g_c.norm().item()),
            }

        g_D = cond_grads["D_rev_traj"]
        for cname, g_c in cond_grads.items():
            gn = float(g_c.norm().item())
            dot_ho = float(torch.dot(g_ho_energy, -g_c).item())
            cond_stats[cname].update({
                "cos_with_D": float(F.cosine_similarity(g_c, g_D, dim=0).item()),
                "cos_with_e2e_5step": float(F.cosine_similarity(g_c, g_e2e, dim=0).item()),
                "cos_with_data_loss": float(F.cosine_similarity(g_c, g_data, dim=0).item()),
                "layer_cos_with_D": layer_cosines(g_c, g_D, layer_groups),
                "dir_deriv_ho_energy_raw": dot_ho,
                "dir_deriv_ho_energy_unit": dot_ho / max(gn, 1e-12),
            })

        results["by_timestep"][str(t)] = cond_stats
        print(
            f"t={t:2d}: "
            + " | ".join(
                f"{c[:1]}: rms={cond_stats[c]['pde_rms']:.3f}, cosD={cond_stats[c]['cos_with_D']:+.3f}, dirU={cond_stats[c]['dir_deriv_ho_energy_unit']:+.3e}"
                for c, _ in cond_specs
            ),
            flush=True,
        )

    (OUT_DIR / "task2_frozen_gradients.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_DIR / 'task2_frozen_gradients.json'}")


if __name__ == "__main__":
    main()
