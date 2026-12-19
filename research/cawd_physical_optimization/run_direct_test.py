"""Direct test of the CAWD physical optimization hypothesis using the actual PhysMARD PhysicalObservationLikelihood.

Compares Native RIC vs CAWD in:
  1. Explicit normalized representation coordinates (direct parity & gradient intervention).
  2. Frozen AE latent tokens: E_native_10k, F_cawd_10k, Ref_pretrained_native.
Uses fixed contact assignments derived from recorded motion so improvements cannot come from contact reclassification.
No training, no parameter updates, no auxiliary loss weights.
"""

import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.AE import AE_models
from models.foot_contact.likelihood import PhysicalObservationLikelihood
from utils.cawd_adapter import CAWDAdapter
from utils.cawd import ric_to_cawd, cawd_to_world_joints
from utils.motion_process import recover_from_ric

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
CAWD_AE_CKPT = Path("/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt")
NAT10K_AE_CKPT = Path("/disk4/jaehoon/bwdr_phase_sep_ae_20261219/E_native_step10000.pt")
NAT_PRE_AE_CKPT = Path("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar")
CAWD_STATS_PATH = ROOT / "research" / "cawd_ae" / "results" / "cawd_stats.npz"
PANEL_PATH = ROOT / "research" / "historical-physical-evaluation" / "dev_panel_256.json"
OUT_DIR = ROOT / "research" / "cawd_physical_optimization" / "results"

FPS = 20.0
LEFT_ANKLE, LEFT_TOE = 7, 10
RIGHT_ANKLE, RIGHT_TOE = 8, 11
FEET_IDX = [7, 8, 10, 11]
UPPER_IDX = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21]


def compute_physical_nll(lik_mod, world_joints, lengths, fixed_states, geom, mode="combined"):
    """Compute exact PhysMARD PhysicalObservationLikelihood NLL (averaged over valid frames/edges).

    mode: 'height', 'pitch', 'velocity', or 'combined'.
    """
    B, T = world_joints.shape[:2]
    device = world_joints.device
    valid = torch.arange(T, device=device)[None] < lengths[:, None]
    valid_e = (torch.arange(T - 1, device=device)[None] + 1) < lengths[:, None]

    total_nll = world_joints.new_tensor(0.0)
    for side_idx, (ank_i, toe_i) in enumerate(((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE))):
        ankle = world_joints[:, :, ank_i]
        toe = world_joints[:, :, toe_i]
        st = fixed_states[side_idx]  # [B, T] long in {0, 1} (airborne or flat sticking)
        frame_ll, edge_ll = lik_mod.compatibility(ankle, toe, geom, lengths)
        # Gather exact state log-prob
        f_ll = torch.gather(frame_ll, 2, st.unsqueeze(-1)).squeeze(-1)
        e_ll = edge_ll[
            torch.arange(B, device=device)[:, None],
            torch.arange(T - 1, device=device)[None, :],
            st[:, :-1],
            st[:, 1:],
        ]
        # Height / pitch / velocity split via exact calls not needed if we compute combined or velocity directly
        if mode == "combined":
            total_nll = total_nll - (f_ll * valid).sum() / valid.sum().clamp_min(1) - (e_ll * valid_e).sum() / valid_e.sum().clamp_min(1)
        elif mode == "velocity":
            total_nll = total_nll - (e_ll * valid_e).sum() / valid_e.sum().clamp_min(1)
        elif mode == "frame":
            total_nll = total_nll - (f_ll * valid).sum() / valid.sum().clamp_min(1)
        else:
            raise ValueError(mode)
    return 0.5 * total_nll


def build_fixed_contacts_and_geom(world_joints, lengths, height_thresh=0.05):
    """Derive fixed contact state (1=flat stick if ball/toe height < 5cm, else 0=airborne) and default foot geometry."""
    B, T = world_joints.shape[:2]
    device = world_joints.device
    geom = torch.zeros(B, 6, device=device)
    geom[:, 0] = 0.05   # heel offset
    geom[:, 1] = 0.05   # ball offset
    geom[:, 2] = 0.12   # toe offset
    states = []
    for ank_i, toe_i in ((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE)):
        h = torch.minimum(world_joints[:, :, ank_i, 1], world_joints[:, :, toe_i, 1])
        st = (h < height_thresh).long()
        states.append(st)
    return states, geom


def motion_metrics_fixed(world_joints, gt_world, lengths, fixed_states):
    """Compute exact before/after metrics with fixed contact assignments."""
    B, T = world_joints.shape[:2]
    valid = (torch.arange(T, device=world_joints.device)[None] < lengths[:, None]).cpu().numpy()
    w = world_joints.detach().cpu().numpy()
    g = gt_world.detach().cpu().numpy()

    stick_spds, ng_spds, swing_spds = [], [], []
    root_spds, root_travels, wb_spds, ub_spds = [], [], [], []
    rel_foot_spds, jerks, pens, pos_devs = [], [], [], []

    for i in range(B):
        L = int(lengths[i].item())
        wi = w[i, :L]
        gi = g[i, :L]
        # World pos deviation from unperturbed original
        pos_devs.append(float(np.sqrt(((wi - gi) ** 2).sum(axis=-1)).mean()))
        # Root horizontal speed & travel
        rd = np.linalg.norm(wi[1:, 0, [0, 2]] - wi[:-1, 0, [0, 2]], axis=-1) * FPS
        root_spds.append(float(rd.mean()))
        root_travels.append(float((rd / FPS).sum()))
        # Whole-body & upper-body speed
        jv = np.linalg.norm(wi[1:] - wi[:-1], axis=-1) * FPS
        wb_spds.append(float(jv.mean()))
        ub_spds.append(float(jv[:, UPPER_IDX].mean()))
        # Relative foot speed
        rel = wi - wi[:, 0:1, :]
        rv_f = np.linalg.norm(rel[1:, FEET_IDX] - rel[:-1, FEET_IDX], axis=-1) * FPS
        rel_foot_spds.append(float(rv_f.mean()))
        # Foot jerk & penetration
        fpos = wi[:, FEET_IDX, :]
        if L >= 4:
            jrk = np.linalg.norm(fpos[3:] - 3 * fpos[2:-1] + 3 * fpos[1:-2] - fpos[:-3], axis=-1) * (FPS ** 3)
            jerks.append(float(jrk.mean()))
        pens.append(float(np.maximum(0.0, -fpos[:, :, 1]).mean()))
        # Fixed-contact sticking vs swing & near-ground
        for side_idx, ank_i in enumerate((LEFT_ANKLE, RIGHT_ANKLE)):
            st = fixed_states[side_idx][i, :L].cpu().numpy()
            fv = np.linalg.norm(wi[1:, ank_i, [0, 2]] - wi[:-1, ank_i, [0, 2]], axis=-1) * FPS * 100.0
            fh = 0.5 * (wi[1:, ank_i, 1] + wi[:-1, ank_i, 1])
            stick_m = (st[:-1] == 1) & (st[1:] == 1)
            swing_m = (st[:-1] == 0) & (st[1:] == 0)
            ng_m = fh < 0.05
            if stick_m.any():
                stick_spds.append(float(fv[stick_m].mean()))
            if swing_m.any():
                swing_spds.append(float(fv[swing_m].mean() / 100.0))
            if ng_m.any():
                ng_spds.append(float(fv[ng_m].mean()))

    r_spd = float(np.mean(root_spds))
    rf_spd = float(np.mean(rel_foot_spds))
    ng_spd = float(np.mean(ng_spds)) if ng_spds else 0.0
    st_spd = float(np.mean(stick_spds)) if stick_spds else 0.0
    cancel = float(1.0 - (ng_spd / 100.0) / max(r_spd + rf_spd, 1e-6))
    return {
        "sticking_cm_s": st_spd,
        "near_ground_cm_s": ng_spd,
        "root_speed_m_s": r_spd,
        "root_travel_m": float(np.mean(root_travels)),
        "swing_foot_speed_m_s": float(np.mean(swing_spds)) if swing_spds else 0.0,
        "rel_foot_speed_m_s": rf_spd,
        "whole_body_speed_m_s": float(np.mean(wb_spds)),
        "upper_body_speed_m_s": float(np.mean(ub_spds)),
        "cancellation_ratio": cancel,
        "foot_jerk_m_s3": float(np.mean(jerks)) if jerks else 0.0,
        "foot_pen_m": float(np.mean(pens)),
        "world_pos_dev_m": float(np.mean(pos_devs)),
    }


def run_intervention_sweep(name, base_tensor, decode_fn, lik_mod, lengths, fixed_states, geom, mode, eps_list):
    """Apply equal-Euclidean-norm negative physical likelihood gradient perturbations."""
    base = base_tensor.detach()
    with torch.no_grad():
        gt_w = decode_fn(base)
        m0 = motion_metrics_fixed(gt_w, gt_w, lengths, fixed_states)
        nll0 = float(compute_physical_nll(lik_mod, gt_w, lengths, fixed_states, geom, mode=mode).item())

    x = base.clone().requires_grad_(True)
    w = decode_fn(x)
    loss = compute_physical_nll(lik_mod, w, lengths, fixed_states, geom, mode=mode)
    grad = torch.autograd.grad(loss, x)[0].detach()
    grad_norm_per_sample = grad.reshape(grad.shape[0], -1).norm(dim=-1, keepdim=True).clamp_min(1e-8)
    # Normalize per sample so every motion gets exact Euclidean perturbation norm eps
    shape_ones = [grad.shape[0]] + [1] * (grad.ndim - 1)
    unit_dir = -grad / grad_norm_per_sample.view(*shape_ones)

    rows = [{"label": name, "mode": mode, "eps": 0.0, "nll": nll0, **m0,
             "slip_red_pct": 0.0, "root_red_pct": 0.0, "swing_red_pct": 0.0, "wb_red_pct": 0.0}]
    for eps in eps_list:
        with torch.no_grad():
            xp = base + eps * unit_dir
            wp = decode_fn(xp)
            if not torch.isfinite(wp).all():
                break
            mp = motion_metrics_fixed(wp, gt_w, lengths, fixed_states)
            nllp = float(compute_physical_nll(lik_mod, wp, lengths, fixed_states, geom, mode=mode).item())
        rows.append({
            "label": name, "mode": mode, "eps": float(eps), "nll": nllp, **mp,
            "slip_red_pct": 100.0 * (m0["sticking_cm_s"] - mp["sticking_cm_s"]) / max(m0["sticking_cm_s"], 1e-6),
            "root_red_pct": 100.0 * (m0["root_speed_m_s"] - mp["root_speed_m_s"]) / max(m0["root_speed_m_s"], 1e-6),
            "swing_red_pct": 100.0 * (m0["swing_foot_speed_m_s"] - mp["swing_foot_speed_m_s"]) / max(m0["swing_foot_speed_m_s"], 1e-6),
            "wb_red_pct": 100.0 * (m0["whole_body_speed_m_s"] - mp["whole_body_speed_m_s"]) / max(m0["whole_body_speed_m_s"], 1e-6),
        })
    return rows, float(grad_norm_per_sample.mean().item())


def find_cost_at_targets(rows, targets=(10.0, 25.0, 50.0)):
    """Interpolate motion-preservation cost ONLY between attained points (no extrapolation)."""
    out = {}
    sorted_r = sorted(rows, key=lambda r: r["slip_red_pct"])
    max_attained = max(r["slip_red_pct"] for r in sorted_r)
    for tgt in targets:
        if max_attained < tgt:
            out[f"target_{int(tgt)}pct"] = {"attained": False, "max_attained_pct": round(max_attained, 2)}
            continue
        # Find bracketing pair
        for a, b in zip(sorted_r[:-1], sorted_r[1:]):
            if a["slip_red_pct"] <= tgt <= b["slip_red_pct"] and b["slip_red_pct"] > a["slip_red_pct"]:
                alpha = (tgt - a["slip_red_pct"]) / (b["slip_red_pct"] - a["slip_red_pct"])
                out[f"target_{int(tgt)}pct"] = {
                    "attained": True,
                    "root_red_pct": float(a["root_red_pct"] + alpha * (b["root_red_pct"] - a["root_red_pct"])),
                    "swing_red_pct": float(a["swing_red_pct"] + alpha * (b["swing_foot_speed_m_s"] - a["swing_foot_speed_m_s"]) if False else a["swing_red_pct"] + alpha * (b["swing_red_pct"] - a["swing_red_pct"])),
                    "wb_red_pct": float(a["wb_red_pct"] + alpha * (b["wb_red_pct"] - a["wb_red_pct"])),
                    "world_pos_dev_m": float(a["world_pos_dev_m"] + alpha * (b["world_pos_dev_m"] - a["world_pos_dev_m"])),
                }
                break
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    lik_mod = PhysicalObservationLikelihood().to(device).eval()

    nat_mean = torch.from_numpy(np.load(DATA_ROOT / "Mean.npy")[:67].astype(np.float32)).to(device)
    nat_std = torch.from_numpy(np.load(DATA_ROOT / "Std.npy")[:67].astype(np.float32)).to(device)
    adapter = CAWDAdapter(CAWD_STATS_PATH).to(device)

    panel_items = json.loads(PANEL_PATH.read_text())["items"][:64]
    ric_list, lens_list = [], []
    for r in panel_items:
        arr = np.load(DATA_ROOT / "new_joint_vecs" / f"{r['motion_id']}.npy")[:, :67].astype(np.float32)
        L = (min(int(r["frames"]), len(arr)) // 4) * 4
        ric_list.append(torch.from_numpy(arr[:L]).to(device))
        lens_list.append(L)
    max_L = max(lens_list)
    B = len(ric_list)
    lengths = torch.tensor(lens_list, device=device, dtype=torch.long)
    ric_pad = torch.zeros(B, max_L, 67, device=device)
    for i, r in enumerate(ric_list):
        ric_pad[i, : lens_list[i]] = r

    # Exact reference world joints, fixed contacts & geometry
    with torch.no_grad():
        gt_world = recover_from_ric(ric_pad, 22)
        fixed_states, geom = build_fixed_contacts_and_geom(gt_world, lengths)

    # 1. Parity & CAWD zero-derivative check
    cawd_raw = ric_to_cawd(ric_pad[:1, :lens_list[0]], lam=0.10)
    w_nat_1 = recover_from_ric(ric_pad[:1, :lens_list[0]], 22)
    w_cawd_1 = cawd_to_world_joints(cawd_raw, lam=0.10)
    nll_nat_1 = float(compute_physical_nll(lik_mod, w_nat_1, lengths[:1], [s[:1, :lens_list[0]] for s in fixed_states], geom[:1], "combined").item())
    nll_cawd_1 = float(compute_physical_nll(lik_mod, w_cawd_1, lengths[:1], [s[:1, :lens_list[0]] for s in fixed_states], geom[:1], "combined").item())

    # Theoretical CAWD property: d(interior foot displacement edge t) / d(root displacement d[t]) == 0
    cawd_g = cawd_raw.clone().detach().requires_grad_(True)
    w_g = cawd_to_world_joints(cawd_g, lam=0.10)
    edge_t = lens_list[0] // 2
    foot_disp_x = (w_g[0, edge_t + 1, LEFT_ANKLE, 0] - w_g[0, edge_t, LEFT_ANKLE, 0])
    grad_cawd_d = torch.autograd.grad(foot_disp_x, cawd_g)[0][0, edge_t, 1:3].abs().max().item()

    ric_g = ric_pad[:1, :lens_list[0]].clone().detach().requires_grad_(True)
    w_rg = recover_from_ric(ric_g, 22)
    foot_disp_rx = (w_rg[0, edge_t + 1, LEFT_ANKLE, 0] - w_rg[0, edge_t, LEFT_ANKLE, 0])
    grad_ric_d = torch.autograd.grad(foot_disp_rx, ric_g)[0][0, edge_t, 1:3].abs().max().item()

    parity = {
        "world_joint_max_abs_diff_m": float((w_nat_1 - w_cawd_1).abs().max().item()),
        "nll_native": nll_nat_1,
        "nll_cawd": nll_cawd_1,
        "nll_abs_diff": abs(nll_nat_1 - nll_cawd_1),
        "cawd_edge_root_disp_max_abs_grad": float(grad_cawd_d),
        "native_edge_root_disp_max_abs_grad": float(grad_ric_d),
    }
    print(f"PARITY: world_diff={parity['world_joint_max_abs_diff_m']:.2e}, nll_diff={parity['nll_abs_diff']:.2e}", flush=True)
    print(f"ROOT-DISP GRAD ON FOOT EDGE: CAWD={grad_cawd_d:.2e}, Native={grad_ric_d:.4f}", flush=True)

    # 2. Direct Representation-Space Interventions (normalized coordinates)
    nat_norm = (ric_pad - nat_mean) / nat_std
    cawd_norm = adapter.encode_ric_to_cawd_norm(ric_pad, lengths)
    decode_nat_rep = lambda x: recover_from_ric(x * nat_std + nat_mean, 22)
    decode_cawd_rep = lambda x: adapter.decode_cawd_norm_to_world_joints(x, lengths)

    # 3. Frozen AE Latent-Space Interventions
    def load_ae(ckpt_path):
        ae = AE_models["AE_Model"](input_width=67).to(device).eval()
        ae.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False)["ae"], strict=True)
        for p in ae.parameters():
            p.requires_grad_(False)
        return ae

    ae_nat10k = load_ae(NAT10K_AE_CKPT)
    ae_cawd10k = load_ae(CAWD_AE_CKPT)
    ae_natpre = load_ae(NAT_PRE_AE_CKPT)
    lat_lens = lengths // 4

    with torch.no_grad():
        z_nat10k = ae_nat10k.encode(nat_norm)
        z_cawd10k = ae_cawd10k.encode(cawd_norm)
        z_natpre = ae_natpre.encode(nat_norm)

    def make_ae_decode(ae, rep_decode_fn):
        def _dec(z):
            dec = ae.decode_for_valid_lengths(z, lat_lens)
            if dec.shape[-1] != 67 and dec.shape[1] == 67:
                dec = dec.transpose(1, 2)
            return rep_decode_fn(dec)
        return _dec

    eps_rep = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    eps_lat = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

    experiments = [
        ("rep_native_ric", nat_norm, decode_nat_rep, eps_rep),
        ("rep_cawd", cawd_norm, decode_cawd_rep, eps_rep),
        ("ae_E_native_10k", z_nat10k, make_ae_decode(ae_nat10k, decode_nat_rep), eps_lat),
        ("ae_F_cawd_10k", z_cawd10k, make_ae_decode(ae_cawd10k, decode_cawd_rep), eps_lat),
        ("ae_Ref_pretrained_native", z_natpre, make_ae_decode(ae_natpre, decode_nat_rep), eps_lat),
    ]

    all_rows = []
    summaries = {}
    for label, tensor, dec_fn, eps_list in experiments:
        summaries[label] = {}
        for mode in ("velocity", "combined"):
            rows, gnorm = run_intervention_sweep(label, tensor, dec_fn, lik_mod, lengths, fixed_states, geom, mode, eps_list)
            all_rows.extend(rows)
            targets = find_cost_at_targets(rows)
            summaries[label][mode] = {
                "init_sticking_cm_s": rows[0]["sticking_cm_s"],
                "init_root_speed_m_s": rows[0]["root_speed_m_s"],
                "grad_norm_mean": gnorm,
                "max_slip_red_pct": max(r["slip_red_pct"] for r in rows),
                "targets": targets,
            }
            print(f"  {label} [{mode}]: init_stick={rows[0]['sticking_cm_s']:.2f} cm/s, "
                  f"max_red={summaries[label][mode]['max_slip_red_pct']:.1f}%, "
                  f"t10={targets['target_10pct']}", flush=True)

    # Save CSV & JSON
    csv_path = OUT_DIR / "pareto_curves.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    out_json = {"n_motions": B, "parity_and_root_grad_check": parity, "summaries": summaries}
    (OUT_DIR / "direct_test_results.json").write_text(json.dumps(out_json, indent=2) + "\n")
    print("\n=== DIRECT PHYSICAL OPTIMIZATION TEST COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
