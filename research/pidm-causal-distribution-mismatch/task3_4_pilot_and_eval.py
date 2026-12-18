"""Task 3 & 4: 300-update controlled pilot training and generation evaluation on Darcy PIDM-ME."""
import csv
import json
import math
import sys
import types
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
SEED = 20261219
N_UPDATES = 300
BATCH_SIZE = 32
EVAL_STEPS = (0, 100, 300)
N_EVAL = 32


def smooth_perturbation(shape, device, generator):
    z = torch.randn(shape, device=device, generator=generator)
    pad = F.pad(z, (2, 2, 2, 2), mode="reflect")
    sm = F.avg_pool2d(pad, kernel_size=5, stride=1)
    return sm / sm.std(unbiased=False).clamp(min=1e-6)


def bootstrap_ci(vals, rng, n_boot=2000):
    vals = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(vals.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def eval_generation(model, diff_utils, res_helper, x_valid_ho, c_res, device, rng):
    model.eval()
    torch.manual_seed(SEED)
    with torch.no_grad():
        x_seq, _ = diff_utils.p_sample_loop(
            None, (N_EVAL, 2, 64, 64), save_output=True, surpress_noise=True,
            use_dynamic_threshold=False, residual_func=res_helper, eval_residuals=False, M_correction=0, N_correction=0,
        )
        gen_x = x_seq[-1].to(device)
        res_gen = res_helper.compute_residual(gen_x, pass_through=True)["residual"][:, :, 0].cpu().numpy().astype(np.float64)

    per_sample_rms = np.sqrt(np.mean(res_gen ** 2, axis=1))
    flat = res_gen.reshape(-1)
    var0 = float(diff_utils.diff_dict["posterior_variance_clipped"][0].item())
    sig_eff0 = math.sqrt(var0 / c_res)
    nll0 = float(np.mean(0.5 * (flat / sig_eff0) ** 2 + math.log(sig_eff0) + 0.5 * math.log(2.0 * math.pi)))

    # Data-distribution fidelity (p and K channels vs held-out validation fields)
    gx_np = gen_x.cpu().numpy()
    vx_np = x_valid_ho.cpu().numpy()
    w_p = float(wasserstein_distance(gx_np[:, 0].reshape(-1), vx_np[:, 0].reshape(-1)))
    w_k = float(wasserstein_distance(gx_np[:, 1].reshape(-1), vx_np[:, 1].reshape(-1)))

    return {
        "per_sample_pde_rms": per_sample_rms.tolist(),
        "pde_rms_ci": bootstrap_ci(per_sample_rms, rng),
        "pde_rms_pooled": float(np.sqrt(np.mean(flat ** 2))),
        "pde_mae": float(np.mean(np.abs(flat))),
        "pde_median_abs": float(np.median(np.abs(flat))),
        "pde_signed_mean": float(np.mean(flat)),
        "pde_signed_sd": float(np.std(flat, ddof=0)),
        "tail_abs_gt_1": float(np.mean(np.abs(flat) > 1.0)),
        "tail_abs_gt_5": float(np.mean(np.abs(flat) > 5.0)),
        "nll_unchanged_t0": nll0,
        "fidelity": {
            "wasserstein_p": w_p,
            "wasserstein_K": w_k,
            "gen_p_mean": float(gx_np[:, 0].mean()),
            "gen_p_sd": float(gx_np[:, 0].std()),
            "gen_K_mean": float(gx_np[:, 1].mean()),
            "gen_K_sd": float(gx_np[:, 1].std()),
        },
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(SEED)

    ckpt_dir = EXT_DIR / "trained_models/darcy/PIDM-ME/model"
    cfg = yaml.safe_load((ckpt_dir / "model.yaml").read_text())
    diff_steps = int(cfg["diff_steps"])
    c_res = float(cfg["c_residual"])
    c_data = float(cfg["c_data"])

    ds_train = Dataset(
        (str(EXT_DIR / "data/darcy/train/p_data.csv"), str(EXT_DIR / "data/darcy/train/K_data.csv")),
        use_double=False,
    )
    ds_valid = Dataset(
        (str(EXT_DIR / "data/darcy/valid/p_data.csv"), str(EXT_DIR / "data/darcy/valid/K_data.csv")),
        use_double=False,
    )
    x_train_all = ds_train.data.to(device)
    x_valid_ho = ds_valid.data[:N_EVAL].to(device)
    n_train = len(x_train_all)

    diff_utils = DenoisingDiffusion(diff_steps, device, residual_grad_guidance=False)

    # Pre-sample matched batches, timesteps, forward noises, and perturbations
    gen_data = torch.Generator(device=device).manual_seed(SEED + 100)
    steps_data = []
    for s in range(N_UPDATES):
        idx = torch.randint(0, n_train, (BATCH_SIZE,), generator=gen_data, device=device)
        t_vec = torch.randint(0, diff_steps, (BATCH_SIZE,), generator=gen_data, device=device)
        noise = torch.randn((BATCH_SIZE, 2, 64, 64), generator=gen_data, device=device)
        pert = smooth_perturbation((BATCH_SIZE, 2, 64, 64), device, gen_data)
        steps_data.append((idx, t_vec, noise, pert))

    arms = [
        "A_orig",
        "B_mod_mismatch",
        "C_sev_mismatch",
        "C_norm_matched",
        "D_rev_traj",
        "E_native_only",
    ]

    all_results = {"config": {"updates": N_UPDATES, "batch_size": BATCH_SIZE, "lr": 1e-4, "c_res": c_res}, "arms": {}}
    init_eval = None

    for arm in arms:
        print(f"\n=== Training Arm: {arm} ===", flush=True)
        model = Unet3D(dim=32, channels=2, sigmoid_last_channel=False).to(device)
        load_model(ckpt_dir / "checkpoint_300000.pt", model)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        res_helper = ResidualsDarcy(
            model=model, fd_acc=2, pixels_per_dim=64, pixels_at_boundary=True,
            reverse_d1=True, device=device, bcs="none", domain_length=1.0,
        )
        params = [p for p in model.parameters() if p.requires_grad]

        evals = {}
        if init_eval is None:
            init_eval = eval_generation(model, diff_utils, res_helper, x_valid_ho, c_res, device, rng)
        evals["0"] = init_eval

        logs = []
        for step in range(1, N_UPDATES + 1):
            model.train()
            idx, t_vec, noise, pert = steps_data[step - 1]
            x0 = x_train_all[idx]

            # Native data loss (100% identical across all arms)
            xt_a = diff_utils.q_sample(
                x0, t_vec, diff_utils.diff_dict["alphas_bar_sqrt"], diff_utils.diff_dict["one_minus_alphas_bar_sqrt"], noise=noise
            )
            x0_pred_a = model(xt_a, t_vec, None)
            p2_w = extract(diff_utils.diff_dict["p2_loss_weight"], t_vec, torch.ones((BATCH_SIZE, 1), device=device))
            data_loss = c_data * ((x0_pred_a - x0).square().mean(dim=(1, 2, 3), keepdim=True).squeeze(-1).squeeze(-1) * p2_w).mean()

            var_t = extract(diff_utils.diff_dict["posterior_variance_clipped"], t_vec, x0)

            if arm == "E_native_only":
                phys_loss = data_loss.new_zeros(())
                proxy_rms = 0.0
            else:
                if arm == "A_orig":
                    xt_phys = xt_a
                    x0_phys = x0_pred_a
                elif arm == "B_mod_mismatch":
                    xt_phys = diff_utils.q_sample(
                        x0 + 0.35 * pert, t_vec, diff_utils.diff_dict["alphas_bar_sqrt"], diff_utils.diff_dict["one_minus_alphas_bar_sqrt"], noise=noise
                    )
                    x0_phys = model(xt_phys, t_vec, None)
                elif arm in ("C_sev_mismatch", "C_norm_matched"):
                    xt_phys = diff_utils.q_sample(
                        x0 + 1.25 * pert, t_vec, diff_utils.diff_dict["alphas_bar_sqrt"], diff_utils.diff_dict["one_minus_alphas_bar_sqrt"], noise=noise
                    )
                    x0_phys = model(xt_phys, t_vec, None)
                elif arm == "D_rev_traj":
                    # Sample actual reverse-process inputs at t_vec (using short 10-step or full 100-step reverse chain)
                    # Full 100-step reverse chain on BATCH_SIZE=32 takes ~0.5s, so we refresh every step or every 2 steps
                    with torch.no_grad():
                        x_seq_cur, _ = diff_utils.p_sample_loop(
                            None, x0.shape, save_output=True, surpress_noise=True,
                            use_dynamic_threshold=False, residual_func=res_helper, eval_residuals=False, M_correction=0, N_correction=0,
                        )
                        xt_phys = torch.stack([x_seq_cur[diff_steps - 1 - int(ti)][bi] for bi, ti in enumerate(t_vec)]).to(device)
                    x0_phys = model(xt_phys, t_vec, None)
                else:
                    raise ValueError(arm)

                res_phys = res_helper.compute_residual(x0_phys, pass_through=True)["residual"]
                proxy_rms = float(res_phys[:, :, 0].detach().square().mean().sqrt().item())
                phys_loss = c_res * (-diff_utils.gaussian_log_likelihood(torch.zeros_like(res_phys), means=res_phys, variance=var_t[:, :, 0])).mean()

                if arm == "C_norm_matched":
                    # Match ||grad_theta phys_loss|| to ||grad_theta A_phys_loss||
                    res_a = res_helper.compute_residual(x0_pred_a, pass_through=True)["residual"]
                    phys_a = c_res * (-diff_utils.gaussian_log_likelihood(torch.zeros_like(res_a), means=res_a, variance=var_t[:, :, 0])).mean()
                    ga = torch.autograd.grad(phys_a, params, retain_graph=True, allow_unused=True)
                    gc = torch.autograd.grad(phys_loss, params, retain_graph=True, allow_unused=True)
                    na = torch.sqrt(sum((g.square().sum() for g in ga if g is not None), torch.tensor(0.0, device=device)))
                    nc = torch.sqrt(sum((g.square().sum() for g in gc if g is not None), torch.tensor(0.0, device=device)))
                    scale_c = (na / nc.clamp(min=1e-8)).detach()
                    phys_loss = phys_loss * scale_c

            total_loss = data_loss + phys_loss
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            logs.append({
                "step": step,
                "data_loss": float(data_loss.item()),
                "phys_loss": float(phys_loss.item()),
                "proxy_pde_rms": proxy_rms,
            })

            if step in EVAL_STEPS:
                ev = eval_generation(model, diff_utils, res_helper, x_valid_ho, c_res, device, rng)
                evals[str(step)] = ev
                print(f"  step={step:3d}: proxy_rms={proxy_rms:.4f}, gen_pde_rms={ev['pde_rms_pooled']:.4f} [{ev['pde_rms_ci']['ci_low']:.4f}, {ev['pde_rms_ci']['ci_high']:.4f}], w_p={ev['fidelity']['wasserstein_p']:.4f}", flush=True)

        # Paired difference vs step 0 and vs E_native_only at step 300
        all_results["arms"][arm] = {"logs": logs, "evals": evals}

    # Paired bootstrap diffs at step 300 vs init and vs E_native_only
    base0 = np.array(init_eval["per_sample_pde_rms"])
    baseE = np.array(all_results["arms"]["E_native_only"]["evals"]["300"]["per_sample_pde_rms"])
    paired = {}
    for arm in arms:
        cur = np.array(all_results["arms"][arm]["evals"]["300"]["per_sample_pde_rms"])
        paired[arm] = {
            "diff_vs_init": bootstrap_ci(cur - base0, rng),
            "diff_vs_E_native": bootstrap_ci(cur - baseE, rng),
        }
    all_results["paired_step300_pde_rms_diffs"] = paired
    (OUT_DIR / "task3_4_pilot_results.json").write_text(json.dumps(all_results, indent=2) + "\n")

    # Save CSV summary
    with (OUT_DIR / "pilot_summary_table.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "step", "proxy_rms_last10", "gen_pde_rms", "gen_pde_mae", "gen_pde_med_abs", "nll_t0", "w_p", "w_K"])
        for arm in arms:
            logs = all_results["arms"][arm]["logs"]
            for s in EVAL_STEPS:
                ev = all_results["arms"][arm]["evals"][str(s)]
                prms = np.mean([r["proxy_pde_rms"] for r in logs[max(0, s - 10) : max(1, s)]]) if s > 0 else 0.0
                w.writerow([
                    arm, s, f"{prms:.4f}", f"{ev['pde_rms_pooled']:.4f}", f"{ev['pde_mae']:.4f}",
                    f"{ev['pde_median_abs']:.4f}", f"{ev['nll_unchanged_t0']:.3f}",
                    f"{ev['fidelity']['wasserstein_p']:.4f}", f"{ev['fidelity']['wasserstein_K']:.4f}",
                ])

    # Plot training curves & generated PDE RMS progression
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for arm, col, ls in (
        ("A_orig", "#1f77b4", "-"),
        ("B_mod_mismatch", "#ff7f0e", "--"),
        ("C_sev_mismatch", "#d62728", "-."),
        ("C_norm_matched", "#9467bd", ":"),
        ("D_rev_traj", "#2ca02c", "-"),
        ("E_native_only", "gray", "--"),
    ):
        logs = all_results["arms"][arm]["logs"]
        if arm != "E_native_only":
            axes[0].plot([r["step"] for r in logs], np.convolve([r["proxy_pde_rms"] for r in logs], np.ones(15)/15, mode="same"), ls=ls, color=col, label=arm)
        axes[1].plot(EVAL_STEPS, [all_results["arms"][arm]["evals"][str(s)]["pde_rms_pooled"] for s in EVAL_STEPS], "o" + ls, color=col, label=arm)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Update step")
    axes[0].set_ylabel("Training-Proxy PDE RMS (15-step MA)")
    axes[0].set_title("Training-Time Physical Proxy RMS")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, which="both", ls=":", alpha=0.4)

    axes[1].set_xlabel("Update step")
    axes[1].set_ylabel("Generated PDE RMS (32 held-out seeds)")
    axes[1].set_title("Actual Full-Generation PDE RMS")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pilot_training_and_generation.png", dpi=160)
    plt.close(fig)
    print("Saved task3_4_pilot_results.json, pilot_summary_table.csv, and pilot_training_and_generation.png")


if __name__ == "__main__":
    main()
