"""Original PIDM (Darcy flow) frozen-checkpoint physical residual distribution audit."""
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
import yaml

PIDM_ROOT = Path("/home/sogang/jaehoon/PhysicsInformedDiffusionModels")
EXT_DIR = Path("/disk4/jaehoon/pidm_darcy_20261219")
sys.path.insert(0, str(EXT_DIR / "pydeps"))
sys.path.insert(0, str(PIDM_ROOT))
sys.modules.setdefault("src.residuals_mechanics_K", types.ModuleType("src.residuals_mechanics_K"))

from src.data_utils import Dataset, generalized_image_to_b_xy_c
from src.denoising_utils import DenoisingDiffusion, extract, load_model
from src.residuals_darcy import ResidualsDarcy
from src.unet_model import Unet3D

OUT_DIR = Path(__file__).resolve().parent / "results"
TIMESTEPS = [0, 9, 19, 39, 59, 79, 99]
SEED = 20261219
N_SAMPLES = 32


def ddim_sample_x0_corrected(diff_utils, xt, t, model, shape, reduced_n_steps, ddim_sampling_eta, self_cond=None):
    """Manuscript-consistent two-call DDIM estimator feeding updated cur_x into call 2."""
    batch, device = shape[0], diff_utils.diff_dict["alphas"].device
    batch_t = (torch.ones(batch, device=device, dtype=torch.long) * t if len(t) == 1 else t).cpu().numpy()
    seqs, seqs_next = [], []
    for t_val in batch_t:
        seq = list(map(int, np.linspace(0, t_val, reduced_n_steps + 2, endpoint=True, dtype=float)))
        seqs.append(list(reversed(seq)))
        seqs_next.append(list(reversed([-1] + list(seq[:-1]))))
    time_pairs = list(zip(torch.tensor(seqs, device=device).T, torch.tensor(seqs_next, device=device).T))

    cur_x = xt
    x0_pred = None
    for t_cur, t_next in time_pairs:
        mask = (t_cur == t_next).float().view(-1, 1, 1, 1)
        x0_pred = model(cur_x, t_cur, self_cond)
        mean = (
            extract(diff_utils.diff_dict["posterior_mean_coef1"], t_cur, cur_x) * x0_pred
            + extract(diff_utils.diff_dict["posterior_mean_coef2"], t_cur, cur_x) * cur_x
        )
        eps_theta = diff_utils.predict_noise_from_mean(cur_x, t_cur, mean)
        if t_next[0] < 0:
            cur_x = x0_pred
            continue
        alpha = extract(diff_utils.diff_dict["alphas_prod"], t_cur, cur_x)
        alpha_next = extract(diff_utils.diff_dict["alphas_prod"], t_next, cur_x)
        sigma = ddim_sampling_eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
        c = (1 - alpha_next - sigma ** 2).sqrt()
        noise = torch.randn_like(cur_x)
        cur_x_ = x0_pred * alpha_next.sqrt() + c * eps_theta + sigma * noise
        cur_x = mask * cur_x + (1 - mask) * cur_x_
    return x0_pred


def extract_interior_and_bc(res_tensor):
    """Separate interior PDE residual (eq_0) and actual non-zero boundary entries (no zero-padding)."""
    # res_tensor: [B, 64*64, 3]
    b = res_tensor.shape[0]
    pde = res_tensor[:, :, 0].reshape(b, 64, 64).cpu().numpy().astype(np.float64)
    bc_0 = res_tensor[:, :, 1].reshape(b, 64, 64).cpu().numpy().astype(np.float64)
    bc_1 = res_tensor[:, :, 2].reshape(b, 64, 64).cpu().numpy().astype(np.float64)
    # Actual boundary pixels only: rows 0, 63 for bc_0; cols 0, 63 for bc_1
    bc_actual = np.concatenate(
        [bc_0[:, 0, :], bc_0[:, -1, :], bc_1[:, :, 0], bc_1[:, :, -1]], axis=1
    )  # [B, 256]
    return pde.reshape(-1), bc_actual.reshape(-1)


def residual_stats(arr, sigma_eff=None, sigma_ref=1.0):
    x = np.asarray(arr, dtype=np.float64)
    mean = float(x.mean())
    sd = float(x.std(ddof=0))
    mae = float(np.mean(np.abs(x)))
    rms = float(np.sqrt(np.mean(x * x)))
    quad = float(np.mean(x * x))
    q = dict(zip(("p01", "p05", "p50", "p95", "p99"), map(float, np.quantile(x, [0.01, 0.05, 0.50, 0.95, 0.99]))))
    # Fixed-reference NLL (sigma_ref)
    nll_ref = float(np.mean(0.5 * (x / sigma_ref) ** 2 + math.log(sigma_ref) + 0.5 * math.log(2.0 * math.pi)))
    out = {
        "n": int(len(x)),
        "mean": mean,
        "sd": sd,
        "mae": mae,
        "rms": rms,
        "quad_energy": quad,
        "quantiles": q,
        "tail_abs_gt_1": float(np.mean(np.abs(x) > 1.0)),
        "tail_abs_gt_5": float(np.mean(np.abs(x) > 5.0)),
        "nll_fixed_ref": nll_ref,
    }
    if sigma_eff is not None:
        z = x / sigma_eff
        nll_t = float(np.mean(0.5 * z * z + math.log(sigma_eff) + 0.5 * math.log(2.0 * math.pi)))
        out["sigma_eff"] = float(sigma_eff)
        out["z_sd"] = float(z.std(ddof=0))
        out["z_rms"] = float(np.sqrt(np.mean(z * z)))
        out["tail_abs_z_gt_2"] = float(np.mean(np.abs(z) > 2.0))
        out["tail_abs_z_gt_3"] = float(np.mean(np.abs(z) > 3.0))
        out["nll_timestep_eff"] = nll_t
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load 32 held-out Darcy validation fields [32, 2, 64, 64]
    ds_valid = Dataset(
        (str(EXT_DIR / "data/darcy/valid/p_data.csv"), str(EXT_DIR / "data/darcy/valid/K_data.csv")),
        use_double=False,
    )
    x0_valid = ds_valid.data[:N_SAMPLES].to(device)  # [32, 2, 64, 64]

    res_helper = ResidualsDarcy(
        model=torch.nn.Identity().to(device), fd_acc=2, pixels_per_dim=64, pixels_at_boundary=True,
        reverse_d1=True, device=device, bcs="none", domain_length=1.0,
    )

    # Condition A: Recorded Darcy solutions
    with torch.no_grad():
        res_rec = res_helper.compute_residual(x0_valid, pass_through=True)["residual"]
    pde_rec, bc_rec = extract_interior_and_bc(res_rec)
    sigma_ref_pde = float(pde_rec.std(ddof=0))
    sigma_ref_bc = float(bc_rec.std(ddof=0))

    summary = {
        "provenance": {
            "source_doi": "10.3929/ethz-b-000674074",
            "note": "Official ETHZ Research Collection archive provides PIDM-ME and PIDM-SE for Darcy; no darcy standard_diffusion checkpoint is included in the archive.",
            "n_validation_samples": N_SAMPLES,
            "timesteps": TIMESTEPS,
            "seed": SEED,
        },
        "task1_ddim_bug_trace": {},
        "A_recorded": {
            "pde": residual_stats(pde_rec, sigma_ref=sigma_ref_pde),
            "bc": residual_stats(bc_rec, sigma_ref=sigma_ref_bc),
        },
        "models": {},
    }
    compact_arrays = {"A_recorded_pde": pde_rec.astype(np.float32), "A_recorded_bc": bc_rec.astype(np.float32)}

    # Shared forward noise for B, C, D across checkpoints
    gen = torch.Generator(device=device).manual_seed(SEED + 41017)
    fwd_noise = torch.randn(x0_valid.shape, generator=gen, device=device)

    for mname in ("PIDM-ME", "PIDM-SE"):
        ckpt_dir = EXT_DIR / "trained_models/darcy" / mname / "model"
        cfg = yaml.safe_load((ckpt_dir / "model.yaml").read_text())
        diff_steps = int(cfg["diff_steps"])
        c_res = float(cfg["c_residual"])

        diff_utils = DenoisingDiffusion(diff_steps, device, residual_grad_guidance=False)
        model = Unet3D(dim=32, channels=2, sigmoid_last_channel=False).to(device)
        load_model(ckpt_dir / "checkpoint_300000.pt", model)
        model.eval().requires_grad_(False)

        # Schedule info
        alphas_prod = diff_utils.diff_dict["alphas_prod"].cpu().numpy()
        post_var = diff_utils.diff_dict["posterior_variance_clipped"].cpu().numpy()
        sched_info = {
            str(t): {
                "alpha_prod": float(alphas_prod[t]),
                "log_snr": float(np.log(alphas_prod[t] / (1.0 - alphas_prod[t]))),
                "posterior_variance": float(post_var[t]),
                "sigma_eff": float(math.sqrt(post_var[t] / c_res)),
            }
            for t in TIMESTEPS
        }

        # Task 1: Deterministic trace of ddim_sample_x0 bug on PIDM-ME (and PIDM-SE)
        if not summary["task1_ddim_bug_trace"]:
            captured_inputs = []
            class _Tracer(torch.nn.Module):
                def forward(self, x, t, sc=None):
                    captured_inputs.append(x.detach().clone())
                    return model(x, t, sc)
            tracer = _Tracer()
            xt_test = diff_utils.q_sample(
                x0_valid[:4], torch.full((4,), 59, device=device, dtype=torch.long),
                diff_utils.diff_dict["alphas_bar_sqrt"], diff_utils.diff_dict["one_minus_alphas_bar_sqrt"],
                noise=fwd_noise[:4],
            )
            with torch.no_grad():
                out_orig, _ = diff_utils.ddim_sample_x0(xt_test, torch.full((4,), 59, device=device, dtype=torch.long), tracer, xt_test.shape, 0, 0.0)
                captured_corr = []
                class _Tracer2(torch.nn.Module):
                    def forward(self, x, t, sc=None):
                        captured_corr.append(x.detach().clone())
                        return model(x, t, sc)
                out_corr = ddim_sample_x0_corrected(diff_utils, xt_test, torch.full((4,), 59, device=device, dtype=torch.long), _Tracer2(), xt_test.shape, 0, 0.0)
            summary["task1_ddim_bug_trace"] = {
                "n_model_calls_orig": len(captured_inputs),
                "call1_minus_xt_max_abs": float((captured_inputs[0] - xt_test).abs().max()),
                "call2_minus_xt_max_abs_orig": float((captured_inputs[1] - xt_test).abs().max()),
                "call2_minus_xt_max_abs_corr": float((captured_corr[1] - xt_test).abs().max()),
                "orig_minus_corr_output_max_abs": float((out_orig - out_corr).abs().max()),
                "bug_confirmed": bool((captured_inputs[1] - xt_test).abs().max() == 0.0 and (captured_corr[1] - xt_test).abs().max() > 0.0),
            }
            print("Task 1 DDIM bug trace:", summary["task1_ddim_bug_trace"])

        res_helper_m = ResidualsDarcy(
            model=model, fd_acc=2, pixels_per_dim=64, pixels_at_boundary=True,
            reverse_d1=True, device=device, bcs="none", domain_length=1.0,
        )
        m_res = {"config": cfg, "schedule": sched_info, "B_direct": {}, "C_ddim_orig": {}, "D_ddim_corr": {}, "F_traj": {}}

        with torch.no_grad():
            for t in TIMESTEPS:
                t_vec = torch.full((N_SAMPLES,), t, device=device, dtype=torch.long)
                xt = diff_utils.q_sample(
                    x0_valid, t_vec,
                    diff_utils.diff_dict["alphas_bar_sqrt"], diff_utils.diff_dict["one_minus_alphas_bar_sqrt"],
                    noise=fwd_noise,
                )
                sig_eff = math.sqrt(float(post_var[t]) / c_res)

                # B: Direct clean-field estimate
                x0_b = model(xt, t_vec, None)
                # C: Original two-call DDIM
                x0_c, _ = diff_utils.ddim_sample_x0(xt, t_vec, model, xt.shape, 0, 0.0)
                # D: Corrected two-call DDIM
                x0_d = ddim_sample_x0_corrected(diff_utils, xt, t_vec, model, xt.shape, 0, 0.0)

                for cname, x0_hat in (("B_direct", x0_b), ("C_ddim_orig", x0_c), ("D_ddim_corr", x0_d)):
                    res_t = res_helper.compute_residual(x0_hat, pass_through=True)["residual"]
                    pde_t, bc_t = extract_interior_and_bc(res_t)
                    m_res[cname][str(t)] = {
                        "pde": residual_stats(pde_t, sigma_eff=sig_eff, sigma_ref=sigma_ref_pde),
                        "bc": residual_stats(bc_t, sigma_eff=sig_eff, sigma_ref=sigma_ref_bc),
                    }
                    if t in (0, 39, 99):
                        compact_arrays[f"{mname}_{cname}_t{t}_pde"] = pde_t.astype(np.float32)

            # E: Full native generation (verify save_output=True matches save_output=False)
            torch.manual_seed(SEED)
            (x_seq_no, _), _ = diff_utils.p_sample_loop(
                None, x0_valid.shape, save_output=True, surpress_noise=True,
                use_dynamic_threshold=False, residual_func=res_helper_m, eval_residuals=True, M_correction=0, N_correction=0,
            )
            torch.manual_seed(SEED)
            x_seq, interm_imgs = diff_utils.p_sample_loop(
                None, x0_valid.shape, save_output=True, surpress_noise=True,
                use_dynamic_threshold=False, residual_func=res_helper_m, eval_residuals=False, M_correction=0, N_correction=0,
            )
            sampler_diff = float((x_seq[-1] - x_seq_no[-1]).abs().max())
            assert sampler_diff == 0.0, f"Sampler mismatch: {sampler_diff}"

            x0_e = x_seq[-1].to(device)
            res_e = res_helper.compute_residual(x0_e, pass_through=True)["residual"]
            pde_e, bc_e = extract_interior_and_bc(res_e)
            sig_eff_0 = math.sqrt(float(post_var[0]) / c_res)
            m_res["E_full_gen"] = {
                "sampler_repro_max_diff": sampler_diff,
                "pde": residual_stats(pde_e, sigma_eff=sig_eff_0, sigma_ref=sigma_ref_pde),
                "bc": residual_stats(bc_e, sigma_eff=sig_eff_0, sigma_ref=sigma_ref_bc),
            }
            compact_arrays[f"{mname}_E_full_gen_pde"] = pde_e.astype(np.float32)
            compact_arrays[f"{mname}_E_full_gen_bc"] = bc_e.astype(np.float32)

            # F: Trajectory intermediate x0_pred (interm_imgs[1 + (diff_steps - 1 - t)])
            for t in TIMESTEPS:
                idx_traj = 1 + (diff_steps - 1 - t)
                x0_f = interm_imgs[idx_traj].to(device)
                sig_eff = math.sqrt(float(post_var[t]) / c_res)
                res_f = res_helper.compute_residual(x0_f, pass_through=True)["residual"]
                pde_f, bc_f = extract_interior_and_bc(res_f)
                m_res["F_traj"][str(t)] = {
                    "pde": residual_stats(pde_f, sigma_eff=sig_eff, sigma_ref=sigma_ref_pde),
                    "bc": residual_stats(bc_f, sigma_eff=sig_eff, sigma_ref=sigma_ref_bc),
                }

        # Ratios: Full Gen vs Proxy t=0 (and t=39)
        m_res["ratios_full_vs_proxy_t0"] = {
            "pde_sd_ratio_vs_C_orig": m_res["E_full_gen"]["pde"]["sd"] / m_res["C_ddim_orig"]["0"]["pde"]["sd"],
            "pde_rms_ratio_vs_C_orig": m_res["E_full_gen"]["pde"]["rms"] / m_res["C_ddim_orig"]["0"]["pde"]["rms"],
            "bc_sd_ratio_vs_C_orig": m_res["E_full_gen"]["bc"]["sd"] / m_res["C_ddim_orig"]["0"]["bc"]["sd"],
            "bc_rms_ratio_vs_C_orig": m_res["E_full_gen"]["bc"]["rms"] / m_res["C_ddim_orig"]["0"]["bc"]["rms"],
        }
        summary["models"][mname] = m_res
        print(f"Completed {mname}: full PDE RMS={m_res['E_full_gen']['pde']['rms']:.4f}, proxy t=0 PDE RMS={m_res['C_ddim_orig']['0']['pde']['rms']:.4f}")

    (OUT_DIR / "darcy_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(OUT_DIR / "compact_darcy_residuals.npz", **compact_arrays)

    # CSV table
    with (OUT_DIR / "darcy_comparison_table.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "condition", "timestep", "pde_sd", "pde_rms", "pde_mae", "pde_nll_ref", "pde_z_sd", "bc_sd", "bc_rms", "bc_mae"])
        ar = summary["A_recorded"]
        w.writerow(["Recorded", "A_recorded", "NA", f"{ar['pde']['sd']:.5f}", f"{ar['pde']['rms']:.5f}", f"{ar['pde']['mae']:.5f}", f"{ar['pde']['nll_fixed_ref']:.3f}", "NA", f"{ar['bc']['sd']:.5f}", f"{ar['bc']['rms']:.5f}", f"{ar['bc']['mae']:.5f}"])
        for mname in ("PIDM-ME", "PIDM-SE"):
            md = summary["models"][mname]
            for cname in ("B_direct", "C_ddim_orig", "D_ddim_corr", "F_traj"):
                for t in TIMESTEPS:
                    p, b = md[cname][str(t)]["pde"], md[cname][str(t)]["bc"]
                    w.writerow([mname, cname, t, f"{p['sd']:.5f}", f"{p['rms']:.5f}", f"{p['mae']:.5f}", f"{p['nll_fixed_ref']:.3f}", f"{p['z_sd']:.4f}", f"{b['sd']:.5f}", f"{b['rms']:.5f}", f"{b['mae']:.5f}"])
            pe, be = md["E_full_gen"]["pde"], md["E_full_gen"]["bc"]
            w.writerow([mname, "E_full_gen", "full", f"{pe['sd']:.5f}", f"{pe['rms']:.5f}", f"{pe['mae']:.5f}", f"{pe['nll_fixed_ref']:.3f}", f"{pe['z_sd']:.4f}", f"{be['sd']:.5f}", f"{be['rms']:.5f}", f"{be['mae']:.5f}"])

    # Plot: PDE RMS vs timestep + Full-gen vs Proxy distribution overlay
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ax = axes[0]
    ax.axhline(summary["A_recorded"]["pde"]["rms"], color="gray", ls="-.", lw=1.8, label="A: Recorded")
    for mname, col in (("PIDM-ME", "#1f77b4"), ("PIDM-SE", "#d62728")):
        md = summary["models"][mname]
        ax.plot(TIMESTEPS, [md["B_direct"][str(t)]["pde"]["rms"] for t in TIMESTEPS], "o:", color=col, alpha=0.7, label=f"{mname} B: Direct")
        ax.plot(TIMESTEPS, [md["C_ddim_orig"][str(t)]["pde"]["rms"] for t in TIMESTEPS], "s-", color=col, label=f"{mname} C: DDIM orig")
        ax.plot(TIMESTEPS, [md["D_ddim_corr"][str(t)]["pde"]["rms"] for t in TIMESTEPS], "^--", color=col, alpha=0.8, label=f"{mname} D: DDIM corr")
        ax.plot(TIMESTEPS, [md["F_traj"][str(t)]["pde"]["rms"] for t in TIMESTEPS], "x-", color=col, alpha=0.6, label=f"{mname} F: Traj")
        ax.axhline(md["E_full_gen"]["pde"]["rms"], color=col, ls="--", lw=2.0, label=f"{mname} E: Full gen")
    ax.set_yscale("log")
    ax.set_xlabel("Diffusion timestep t")
    ax.set_ylabel("Interior PDE Residual RMS")
    ax.set_title("Original PIDM (Darcy): Proxy vs Full Generation")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", ls=":", alpha=0.5)

    ax = axes[1]
    xlim = (-3.0, 3.0)
    for key, lbl, col, ls in (
        ("A_recorded_pde", "A: Recorded", "gray", "-."),
        ("PIDM-ME_C_ddim_orig_t0_pde", "PIDM-ME C (t=0)", "#1f77b4", "-"),
        ("PIDM-ME_E_full_gen_pde", "PIDM-ME E (Full Gen)", "#1f77b4", "--"),
        ("PIDM-SE_C_ddim_orig_t0_pde", "PIDM-SE C (t=0)", "#d62728", "-"),
        ("PIDM-SE_E_full_gen_pde", "PIDM-SE E (Full Gen)", "#d62728", "--"),
    ):
        vals = compact_arrays[key]
        vals = vals[(vals >= xlim[0]) & (vals <= xlim[1])]
        hist, edges = np.histogram(vals, bins=70, range=xlim, density=True)
        ax.plot(0.5 * (edges[:-1] + edges[1:]), hist, ls=ls, color=col, lw=1.8, label=lbl)
    ax.set_yscale("log")
    ax.set_xlabel("Interior PDE Residual")
    ax.set_ylabel("Log Density")
    ax.set_title("Interior PDE Residual Distribution (Proxy t=0 vs Full Gen)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", ls=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "darcy_distributions.png", dpi=160)
    plt.close(fig)
    print("Saved darcy_audit_summary.json, darcy_comparison_table.csv, and darcy_distributions.png")


if __name__ == "__main__":
    main()
