"""Evaluate MDM (A, B, C, D, trajectory) vs MARDM on the matched 32-motion panel."""
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "transfer", ROOT / "research/physical-likelihood-transfer/run_transfer_diagnostic.py"
)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

from models.PhysMARD import physmard_manuscript
from models.joint_objective import joint_posterior_terms
from train_physmard import load_generator, motion_feet
from utils.motion_process import recover_from_ric

DIAG_DIR = Path(__file__).resolve().parent
EXT_DIR = Path("/disk4/jaehoon/mdm_proxy_control_20261219")
OUT_DIR = DIAG_DIR / "results"
TIMESTEPS = [0, 4, 9, 19, 29, 39, 49]


def summarize_phys_arrays(vx, vz, speed_cm, nll_list, quad_list, root_sp_list, wb_sp_list, cancel_list, target_sd):
    vx = np.asarray(vx, dtype=np.float64)
    vz = np.asarray(vz, dtype=np.float64)
    sp = np.asarray(speed_cm, dtype=np.float64)
    cov_xz = float(np.mean((vx - vx.mean()) * (vz - vz.mean()))) if len(vx) else 0.0
    comp_sd = math.sqrt(0.5 * (float(vx.var(ddof=0)) + float(vz.var(ddof=0)))) if len(vx) else 0.0
    return {
        "n_stick_obs": int(len(vx)),
        "vx_mean_m_s": float(vx.mean()),
        "vx_sd_m_s": float(vx.std(ddof=0)),
        "vz_mean_m_s": float(vz.mean()),
        "vz_sd_m_s": float(vz.std(ddof=0)),
        "comp_sd_cm_s": comp_sd * 100.0,
        "comp_var_m2_s2": comp_sd * comp_sd,
        "cov_vx_vz": cov_xz,
        "speed_mean_cm_s": float(sp.mean()),
        "speed_sd_cm_s": float(sp.std(ddof=0)),
        "exceed_5": float(np.mean(sp > 5.0)),
        "exceed_10": float(np.mean(sp > 10.0)),
        "exceed_20": float(np.mean(sp > 20.0)),
        "rayleigh_ks": float(stats.kstest(sp / 100.0, "rayleigh", args=(0.0, target_sd)).statistic),
        "physical_nll": float(np.mean(nll_list)),
        "quad_energy": float(np.mean(quad_list)),
        "root_speed_m_s": float(np.mean(root_sp_list)),
        "wb_speed_m_s": float(np.mean(wb_sp_list)),
        "cancellation": float(np.mean([c for c in cancel_list if c is not None])),
    }


def eval_phys67_batch(m, phys67, lens, geom, states, cal, em, es, tm, ts, device):
    """Evaluate [32, 196, 67] physical motion using exact PhysMARD evaluate_batch."""
    norm_eval = (torch.as_tensor(phys67, device=device, dtype=torch.float32) - em[None, None, :]) / es[None, None, :]
    evaluated = T.evaluate_batch(m, norm_eval.cpu().numpy(), lens.tolist(), geom, states, cal, em, es, tm, ts, device)
    vx, vz, sp = [], [], []
    nll, quad, rsp, wb, cancel = [], [], [], [], []
    for metric, fr in evaluated:
        vv = fr["valid_velocity"] & fr["valid_frame"] & (fr["transition_class"] == 0)
        if vv.any():
            vx.append(fr["velocity_xz_m_s"][..., 0][vv])
            vz.append(fr["velocity_xz_m_s"][..., 1][vv])
            sp.append(fr["velocity_speed_cm_s"][vv])
        nll.append(metric["nll_per_valid_observation_nats"]["total"])
        quad.append(sum(metric["quadratic_per_valid_observation"].values()) / 3.0)
        rsp.append(metric["root_mean_speed_m_s"])
        wb.append(metric["root_relative_joint_velocity_rms_m_s"])
        cancel.append(metric["root_foot_cancellation"])
    return (
        np.concatenate(vx), np.concatenate(vz), np.concatenate(sp),
        summarize_phys_arrays(np.concatenate(vx), np.concatenate(vz), np.concatenate(sp), nll, quad, rsp, wb, cancel, cal["stick_speed_sd"]),
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    panel_json = json.loads((DIAG_DIR / "panel_32.json").read_text())
    cal = panel_json["cal_J3_common"]
    panel_meta = panel_json["motions"]
    pidx_list = [r["panel_index"] for r in panel_meta]
    pidx_set = set(pidx_list)

    p_npz = np.load(EXT_DIR / "matched_panel_32.npz", allow_pickle=False)
    mdm_npz = np.load(EXT_DIR / "mdm_outputs_32.npz", allow_pickle=False)

    em = torch.as_tensor(np.load(T.EM).astype(np.float32), device=device)
    es = torch.as_tensor(np.load(T.ES).astype(np.float32), device=device)
    tm = torch.as_tensor(np.load(T.DATA / "Mean.npy").astype(np.float32), device=device)
    ts = torch.as_tensor(np.load(T.DATA / "Std.npy").astype(np.float32), device=device)

    gm = json.loads(T.GMAN.read_text())
    posterior, _, _ = T.load_posterior(Path(gm["j3_checkpoint"]), Path(gm["corrected_p3_checkpoint"]), device)
    m = physmard_manuscript(
        ae_dim=512, cond_mode="text", prediction="xstart", use_kl=False,
        contact_conditioning=True, contact_attention_mode="aligned_local",
    ).to(device)
    load_generator(m, T.BASE, Path(gm["generator_checkpoint"]), "ema")
    m.eval().requires_grad_(False)

    lens = p_npz["lengths"]
    geom = p_npz["teacher_geom"]
    states = p_npz["teacher_states"]
    rec_phys67 = p_npz["motion_263"][:, :, :67]

    results = {"mdm": {}, "mardm": {}, "comparisons": {}}
    compact_arrays = {}

    with torch.no_grad():
        # A. Recorded motion
        vx, vz, sp, st_rec = eval_phys67_batch(m, rec_phys67, lens, geom, states, cal, em, es, tm, ts, device)
        results["mdm"]["A_recorded"] = st_rec
        compact_arrays["recorded_stick_vx"] = vx
        compact_arrays["recorded_stick_vz"] = vz
        compact_arrays["recorded_stick_speed_cm"] = sp

        # B. Direct x0, C. Two-call DDIM, Traj
        for cname, key in (("B_direct_x0", "direct_x0"), ("C_twocall_ddim", "twocall_ddim_x0"), ("D_traj_x0", "traj_x0")):
            results["mdm"][cname] = {}
            for ti, t in enumerate(TIMESTEPS):
                vx, vz, sp, st_t = eval_phys67_batch(m, mdm_npz[key][ti], lens, geom, states, cal, em, es, tm, ts, device)
                results["mdm"][cname][str(t)] = st_t
                if t in (0, 29, 49):
                    compact_arrays[f"mdm_{cname}_t{t}_vx"] = vx
                    compact_arrays[f"mdm_{cname}_t{t}_vz"] = vz
                    compact_arrays[f"mdm_{cname}_t{t}_speed_cm"] = sp

        # D. Full MDM generation (external recorded contact labels)
        vx, vz, sp, st_full = eval_phys67_batch(m, mdm_npz["full_gen"], lens, geom, states, cal, em, es, tm, ts, device)
        results["mdm"]["D_full_gen_external_contact"] = st_full
        compact_arrays["mdm_full_ext_vx"] = vx
        compact_arrays["mdm_full_ext_vz"] = vz
        compact_arrays["mdm_full_ext_speed_cm"] = sp

        # D. Full MDM generation (independently inferred P3 contact states + geometric near-ground mask)
        gen_train = (torch.as_tensor(mdm_npz["full_gen"], device=device) - tm[None, None]) / ts[None, None]
        gen_text = m.encode_text([r["caption"] for r in panel_meta])
        lens_t = torch.as_tensor(lens, device=device, dtype=torch.long)
        ank, toe = motion_feet(gen_train, lens_t, tm, ts)
        torch.manual_seed(20261219)
        inf_geom, inf_states, *_ = joint_posterior_terms(posterior, ank, toe, lens_t, gen_text)
        inf_states_pad = np.zeros((32, 2, 196), dtype=np.int64)
        inf_states_pad[:] = inf_states.cpu().numpy()
        vx_i, vz_i, sp_i, st_inf = eval_phys67_batch(
            m, mdm_npz["full_gen"], lens, inf_geom.cpu().numpy(), inf_states_pad, cal, em, es, tm, ts, device
        )
        results["mdm"]["D_full_gen_inferred_contact"] = st_inf

        # Geometric near-ground mask (ankle_y <= 0.06 m across valid velocity frames)
        j_mdm = recover_from_ric(torch.as_tensor(mdm_npz["full_gen"], device=device), 22).cpu().numpy()
        ng_vx, ng_vz, ng_sp = [], [], []
        for bi, n in enumerate(lens):
            ank_xz = j_mdm[bi, :n, [7, 8]][:, :, (0, 2)]
            ank_y = j_mdm[bi, :n, [7, 8], 1]
            v_xz = np.diff(ank_xz, axis=0) * 20.0
            ng = (ank_y[:-1] <= 0.06) & (ank_y[1:] <= 0.06)
            if ng.any():
                ng_vx.append(v_xz[..., 0][ng])
                ng_vz.append(v_xz[..., 1][ng])
                ng_sp.append(np.linalg.norm(v_xz, axis=-1)[ng] * 100.0)
        ng_vx, ng_vz, ng_sp = np.concatenate(ng_vx), np.concatenate(ng_vz), np.concatenate(ng_sp)
        results["mdm"]["D_full_gen_near_ground_ankle"] = {
            "n_obs": int(len(ng_vx)),
            "comp_sd_cm_s": math.sqrt(0.5 * (float(ng_vx.var(ddof=0)) + float(ng_vz.var(ddof=0)))) * 100.0,
            "speed_mean_cm_s": float(ng_sp.mean()),
            "exceed_5": float(np.mean(ng_sp > 5.0)),
            "exceed_10": float(np.mean(ng_sp > 10.0)),
            "exceed_20": float(np.mean(ng_sp > 20.0)),
        }

    # Matched MARDM reference on the exact same 32 panel_indices (slot=0 for 1-seed match)
    meta = [json.loads(l) for l in (ROOT / "research/physical-likelihood-transfer/per_motion_results.jsonl").read_text().splitlines()]
    npz = np.load(ROOT / "research/physical-likelihood-transfer/frame_level_physical_residuals.npz", allow_pickle=False)
    v_xz_all = npz["velocity_xz_m_s"]
    v_sp_all = npz["velocity_speed_cm_s"]
    vf_all = npz["valid_frame"]
    vv_all = npz["valid_velocity"]
    tc_all = npz["transition_class"]

    def collect_mardm(ckpt_name, src, t_val=None, cond_mode="teacher_conditioned", cfg=None):
        vx, vz, sp = [], [], []
        nll, quad, rsp, wb, cancel = [], [], [], [], []
        for i, r in enumerate(meta):
            if r["calibration"] != "J3_common" or r["generator_checkpoint"] != ckpt_name or r["generator_weights"] != "ema":
                continue
            if r["source"] != src or r["panel_index"] not in pidx_set or r["seed_slot"] != 0:
                continue
            if t_val is not None and r["timestep"] != t_val:
                continue
            if r["condition_mode"] != cond_mode:
                continue
            if cfg is not None and r["CFG"] != cfg:
                continue
            m_stk = vf_all[i] & vv_all[i] & (tc_all[i] == 0)
            if m_stk.any():
                vx.append(v_xz_all[i, ..., 0][m_stk])
                vz.append(v_xz_all[i, ..., 1][m_stk])
                sp.append(v_sp_all[i][m_stk])
            nll.append(r["nll_per_valid_observation_nats"]["total"])
            quad.append(sum(r["quadratic_per_valid_observation"].values()) / 3.0)
            rsp.append(r["root_mean_speed_m_s"])
            wb.append(r["root_relative_joint_velocity_rms_m_s"])
            cancel.append(r["root_foot_cancellation"])
        vx, vz, sp = np.concatenate(vx), np.concatenate(vz), np.concatenate(sp)
        return vx, vz, sp, summarize_phys_arrays(vx, vz, sp, nll, quad, rsp, wb, cancel, cal["stick_speed_sd"])

    for mname in ("P0", "J3"):
        out_key = "P0" if mname == "P0" else "Constant_J3"
        results["mardm"][out_key] = {"two_call_DDIM": {}}
        for t in TIMESTEPS:
            _, _, _, st_t = collect_mardm(mname, "training_two_call_DDIM", t_val=t, cond_mode="teacher_conditioned")
            results["mardm"][out_key]["two_call_DDIM"][str(t)] = st_t
        vx_t, vz_t, sp_t, st_text = collect_mardm(mname, "full_MAR_generation", cond_mode="text_prior", cfg=1.0)
        _, _, _, st_teach = collect_mardm(mname, "full_MAR_generation", cond_mode="teacher_conditioned", cfg=1.0)
        results["mardm"][out_key]["full_MAR_text_CFG1"] = st_text
        results["mardm"][out_key]["full_MAR_teacher_CFG1"] = st_teach
        compact_arrays[f"mardm_{out_key}_text_vx"] = vx_t
        compact_arrays[f"mardm_{out_key}_text_vz"] = vz_t
        compact_arrays[f"mardm_{out_key}_text_speed_cm"] = sp_t

    # Primary comparison ratios (Full Gen vs Proxy t=0)
    def ratio_block(full_st, proxy_st):
        return {
            "sd_ratio_gen_over_proxy": full_st["comp_sd_cm_s"] / proxy_st["comp_sd_cm_s"],
            "var_ratio_gen_over_proxy": full_st["comp_var_m2_s2"] / proxy_st["comp_var_m2_s2"],
            "nll_diff_gen_minus_proxy": full_st["physical_nll"] - proxy_st["physical_nll"],
            "exceed20_diff": full_st["exceed_20"] - proxy_st["exceed_20"],
            "cancel_diff": full_st["cancellation"] - proxy_st["cancellation"],
        }

    results["comparisons"] = {
        "MDM_full_ext_vs_twocall_t0": ratio_block(results["mdm"]["D_full_gen_external_contact"], results["mdm"]["C_twocall_ddim"]["0"]),
        "MDM_full_ext_vs_direct_t0": ratio_block(results["mdm"]["D_full_gen_external_contact"], results["mdm"]["B_direct_x0"]["0"]),
        "MDM_full_inf_vs_twocall_t0": ratio_block(results["mdm"]["D_full_gen_inferred_contact"], results["mdm"]["C_twocall_ddim"]["0"]),
        "MARDM_P0_text_vs_proxy_t0": ratio_block(results["mardm"]["P0"]["full_MAR_text_CFG1"], results["mardm"]["P0"]["two_call_DDIM"]["0"]),
        "MARDM_ConstantJ3_text_vs_proxy_t0": ratio_block(results["mardm"]["Constant_J3"]["full_MAR_text_CFG1"], results["mardm"]["Constant_J3"]["two_call_DDIM"]["0"]),
    }

    (OUT_DIR / "mdm_vs_mardm_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    np.savez_compressed(OUT_DIR / "compact_residual_arrays_32.npz", **compact_arrays)

    # Export CSV table
    with (OUT_DIR / "comparison_table.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_condition", "comp_sd_cm_s", "speed_mean_cm_s", "exceed_5", "exceed_10", "exceed_20", "physical_nll", "root_speed_m_s", "wb_speed_m_s", "cancellation"])
        rows_csv = [
            ("Recorded (32 motions)", results["mdm"]["A_recorded"]),
            ("MDM B Direct x0 t=0", results["mdm"]["B_direct_x0"]["0"]),
            ("MDM B Direct x0 t=29", results["mdm"]["B_direct_x0"]["29"]),
            ("MDM C Two-Call DDIM t=0", results["mdm"]["C_twocall_ddim"]["0"]),
            ("MDM C Two-Call DDIM t=29", results["mdm"]["C_twocall_ddim"]["29"]),
            ("MDM D Full Gen (ext contact)", results["mdm"]["D_full_gen_external_contact"]),
            ("MDM D Full Gen (inf P3 contact)", results["mdm"]["D_full_gen_inferred_contact"]),
            ("MARDM P0 Proxy t=0", results["mardm"]["P0"]["two_call_DDIM"]["0"]),
            ("MARDM P0 Full MAR (text CFG=1)", results["mardm"]["P0"]["full_MAR_text_CFG1"]),
            ("MARDM Constant_J3 Proxy t=0", results["mardm"]["Constant_J3"]["two_call_DDIM"]["0"]),
            ("MARDM Constant_J3 Full MAR (text CFG=1)", results["mardm"]["Constant_J3"]["full_MAR_text_CFG1"]),
        ]
        for label, st_d in rows_csv:
            w.writerow([
                label, f"{st_d['comp_sd_cm_s']:.3f}", f"{st_d['speed_mean_cm_s']:.2f}",
                f"{st_d['exceed_5']:.4f}", f"{st_d['exceed_10']:.4f}", f"{st_d['exceed_20']:.4f}",
                f"{st_d['physical_nll']:.3f}", f"{st_d['root_speed_m_s']:.3f}",
                f"{st_d['wb_speed_m_s']:.3f}", f"{st_d['cancellation']:.3f}",
            ])

    # Plot 1: Sticking speed & component SD across timesteps (MDM vs MARDM) + distribution overlays
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ax = axes[0]
    ax.axhline(cal["stick_speed_sd"] * 100.0, color="k", ls=":", lw=2.0, label="Target Gaussian SD (6.04 cm/s)")
    ax.axhline(results["mdm"]["A_recorded"]["comp_sd_cm_s"], color="gray", ls="-.", lw=1.8, label="Recorded motion")
    ax.plot(TIMESTEPS, [results["mdm"]["B_direct_x0"][str(t)]["comp_sd_cm_s"] for t in TIMESTEPS], "o-", label="MDM B: Direct x0")
    ax.plot(TIMESTEPS, [results["mdm"]["C_twocall_ddim"][str(t)]["comp_sd_cm_s"] for t in TIMESTEPS], "s-", label="MDM C: Two-Call DDIM")
    ax.plot(TIMESTEPS, [results["mdm"]["D_traj_x0"][str(t)]["comp_sd_cm_s"] for t in TIMESTEPS], "^--", label="MDM D: Reverse traj x0")
    ax.plot(TIMESTEPS, [results["mardm"]["P0"]["two_call_DDIM"][str(t)]["comp_sd_cm_s"] for t in TIMESTEPS], "d:", label="MARDM P0: Two-Call DDIM")
    ax.axhline(results["mdm"]["D_full_gen_external_contact"]["comp_sd_cm_s"], color="C0", ls="--", lw=1.8, label="MDM D Full Gen (ext)")
    ax.axhline(results["mardm"]["P0"]["full_MAR_text_CFG1"]["comp_sd_cm_s"], color="C4", ls="--", lw=1.8, label="MARDM P0 Full MAR (text)")
    ax.set_xlabel("Diffusion timestep t")
    ax.set_ylabel("Sticking velocity component SD (cm/s)")
    ax.set_title("MDM vs MARDM: Proxy Estimator vs Full Generation")
    ax.legend(fontsize=7.5)
    ax.grid(True, ls=":", alpha=0.5)

    ax = axes[1]
    sd_cm = cal["stick_speed_sd"] * 100.0
    xs = np.linspace(0, 60, 300)
    ax.plot(xs, (xs / sd_cm**2) * np.exp(-0.5 * (xs / sd_cm) ** 2), "k-", lw=2.2, label="Target Rayleigh (6.04 cm/s)")
    for key, lbl, col, ls in (
        ("recorded_stick_speed_cm", "Recorded", "gray", "-."),
        ("mdm_C_twocall_ddim_t0_speed_cm", "MDM C Two-Call DDIM t=0", "#1f77b4", "-"),
        ("mdm_full_ext_speed_cm", "MDM D Full Gen (ext)", "#d62728", "--"),
        ("mardm_P0_text_speed_cm", "MARDM P0 Full MAR (text)", "#9467bd", ":"),
    ):
        vals = compact_arrays[key]
        vals = vals[vals <= 60.0]
        hist, edges = np.histogram(vals, bins=50, range=(0, 60), density=True)
        ax.plot(0.5 * (edges[:-1] + edges[1:]), hist, ls=ls, color=col, lw=1.8, label=lbl)
    ax.set_xlabel("Sticking speed (cm/s)")
    ax.set_ylabel("Density")
    ax.set_title("Sticking Speed Distribution Overlay (32 Motions)")
    ax.legend(fontsize=8)
    ax.grid(True, ls=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "mdm_vs_mardm_distributions.png", dpi=160)
    plt.close(fig)
    print("Saved mdm_vs_mardm_summary.json, comparison_table.csv, and plot")


if __name__ == "__main__":
    main()
