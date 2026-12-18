"""Stage 2: Reassess c_PIDM calibration across three perspectives (A, B, C)."""
import argparse
import contextlib
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from train_physmard import load_generator, motion_feet, _gradient_vector, _gradient_norm, _gradient_cosine
from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.joint_objective import joint_posterior_terms
from utils.datasets import Text2MotionDataset

TIMESTEPS = (0, 4, 9, 19, 24, 29, 39, 44, 49)
OUT_DIR = Path(__file__).resolve().parent / "results"


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@contextlib.contextmanager
def fixed_a_timestep(model, k):
    """Locally force DiffMLPs.nelbo_loss to use fixed timestep k without modifying production code."""
    orig = model.DiffMLPs.nelbo_loss
    observed_timesteps = []

    def wrapped(target, z, sequence_ids, num_sequences, batch_mul=1, timesteps=None, noise=None):
        if timesteps is not None:
            raise AssertionError("Expected production forward_loss to pass timesteps=None")
        forced = torch.full((target.shape[0],), int(k), device=target.device, dtype=torch.long)
        observed_timesteps.append(forced)
        return orig(target, z, sequence_ids, num_sequences, batch_mul=batch_mul, timesteps=forced, noise=noise)

    model.DiffMLPs.nelbo_loss = wrapped
    try:
        yield observed_timesteps
    finally:
        model.DiffMLPs.nelbo_loss = orig


def summarize_ratios(ratios, cosines, a_norms, b_norms):
    ratios = np.asarray(ratios, dtype=np.float64)
    if not np.isfinite(ratios).all() or (ratios <= 0).any():
        raise RuntimeError("Invalid gradient ratios")
    med = float(np.median(ratios))
    mx = float(np.max(ratios))
    cand = {"median": 0.075 / med, "maximum": 0.20 / mx}
    selected = min(cand, key=cand.get)
    return {
        "n_measurements": int(len(ratios)),
        "A_norm_mean": float(np.mean(a_norms)),
        "A_norm_median": float(np.median(a_norms)),
        "B_norm_c1_mean": float(np.mean(b_norms)),
        "B_norm_c1_median": float(np.median(b_norms)),
        "ratio_c1_median": med,
        "ratio_c1_max": mx,
        "ratio_c1_mean": float(np.mean(ratios)),
        "cosine_mean": float(np.mean(cosines)),
        "cosine_median": float(np.median(cosines)),
        "candidates": cand,
        "criterion": selected,
        "selected_coefficient": cand[selected],
    }


def run_model_diagnostics(cfg, checkpoint_path, device, label):
    seed_all(cfg["seed"])
    data = Path(cfg["dataset_dir"]) / "HumanML3D"
    mn = np.load(data / "Mean.npy").astype("float32")
    sd = np.load(data / "Std.npy").astype("float32")
    mean = torch.tensor(mn, device=device)
    std = torch.tensor(sd, device=device)
    ds = Text2MotionDataset(
        mn, sd, str(data / "train.txt"), "t2m", str(data / "new_joint_vecs"), str(data / "texts"), 4, 196, 20, evaluation=False
    )
    loader = DataLoader(
        ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )

    ae = AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(torch.load(cfg["ae_checkpoint"], map_location="cpu", weights_only=False)["ae"])
    ae.to(device).eval().requires_grad_(False)

    model = physmard_manuscript(
        ae_dim=ae.output_emb_width,
        cond_mode="text",
        prediction="xstart",
        use_kl=False,
        contact_conditioning=True,
        contact_attention_mode="aligned_local",
    ).to(device)
    p0 = load_generator(model, cfg["base_checkpoint"], cfg["p0_checkpoint"])
    posterior = P3PosteriorConditioner(cfg["p3_checkpoint"], cfg["p3_config"], device).posterior

    names = set(p0["metadata"]["trainable_names"])
    for n, v in model.named_parameters():
        v.requires_grad_(n in names)
    model.train()
    parameters = [v for v in model.parameters() if v.requires_grad]

    batches = []
    for b, (captions, motion, lengths) in enumerate(loader):
        if b == 4:
            break
        motion = motion.to(device).float()
        lengths = lengths.to(device).long()
        seed_all(cfg["seed"] + 1000 + b)
        with torch.no_grad():
            latent = ae.encode(motion)
            text = model.encode_text(captions)
            ankle, toe = motion_feet(motion, lengths, mean, std)
            geom, states, *_ = joint_posterior_terms(posterior, ankle, toe, lengths, text)
            noise = torch.randn_like(latent)
        batches.append((captions, lengths, latent, geom, states, noise))

    if checkpoint_path is not None:
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        posterior.load_state_dict(ck["posterior"])
        del ck

    # Perspective A: Actual training convention (mixed A token-level t, mixed B sequence-level t)
    # 9 reproducible draws per batch -> 36 measurements
    rows_A = []
    for b, (captions, lengths, latent, geom, states, noise) in enumerate(batches):
        for draw in range(9):
            seed_all(cfg["seed"] + 5000 + b * 100 + draw)
            _, _, A, _ = model.forward_loss(
                latent, captions, lengths // 4, decoder=None, geometry=geom, contact_states=states, return_terms=True
            )
            seed_all(cfg["seed"] + 6000 + b * 100 + draw)
            _, B, metrics, seq_t = model.differentiable_physics_proxy(
                latent,
                captions,
                lengths // 4,
                decoder=lambda z: ae.decode_for_valid_lengths(z, lengths // 4),
                mean=mean,
                std=std,
                geometry=geom,
                contact_states=states,
                contact_calibration=posterior.scales(),
                sequence_t=None,
                noise=noise,
                c_pidm=1.0,
            )
            ag = _gradient_vector(A, parameters)
            bg = _gradient_vector(B, parameters)
            an = _gradient_norm(ag)
            bn = _gradient_norm(bg)
            rows_A.append(
                {
                    "batch": b,
                    "draw": draw,
                    "sequence_t": [int(x) for x in seq_t.tolist()],
                    "A": float(A.detach()),
                    "B": float(B.detach()),
                    "A_norm": an,
                    "B_norm": bn,
                    "ratio": bn / an if an else None,
                    "cosine": _gradient_cosine(ag, bg),
                }
            )
            del ag, bg, A, B, metrics

    summary_A = summarize_ratios(
        [r["ratio"] for r in rows_A],
        [r["cosine"] for r in rows_A],
        [r["A_norm"] for r in rows_A],
        [r["B_norm"] for r in rows_A],
    )

    # Verify direct autograd scaling on Perspective A (batch 0, draw 0)
    c_test = summary_A["selected_coefficient"]
    captions, lengths, latent, geom, states, noise = batches[0]
    seed_all(cfg["seed"] + 6000)
    _, B_scaled, _, seq_t_check = model.differentiable_physics_proxy(
        latent,
        captions,
        lengths // 4,
        decoder=lambda z: ae.decode_for_valid_lengths(z, lengths // 4),
        mean=mean,
        std=std,
        geometry=geom,
        contact_states=states,
        contact_calibration=posterior.scales(),
        sequence_t=None,
        noise=noise,
        c_pidm=c_test,
    )
    assert [int(x) for x in seq_t_check.tolist()] == rows_A[0]["sequence_t"]
    bn_scaled = _gradient_norm(_gradient_vector(B_scaled, parameters))
    scale_rel_err_A = abs(bn_scaled - c_test * rows_A[0]["B_norm"]) / max(c_test * rows_A[0]["B_norm"], 1e-12)

    # Perspective B: Matched-timestep diagnostic (both A and B forced to same fixed timestep k)
    rows_B = []
    for b, (captions, lengths, latent, geom, states, noise) in enumerate(batches):
        for k in TIMESTEPS:
            seed_all(cfg["seed"] + 2000 + b)
            with fixed_a_timestep(model, k) as obs_t:
                _, _, A, _ = model.forward_loss(
                    latent, captions, lengths // 4, decoder=None, geometry=geom, contact_states=states, return_terms=True
                )
            assert len(obs_t) == 1 and bool((obs_t[0] == k).all()), f"A timestep control failed for k={k}"

            seq = torch.full((len(lengths),), k, device=device, dtype=torch.long)
            seed_all(cfg["seed"] + 3000 + b)
            _, B, metrics, _ = model.differentiable_physics_proxy(
                latent,
                captions,
                lengths // 4,
                decoder=lambda z: ae.decode_for_valid_lengths(z, lengths // 4),
                mean=mean,
                std=std,
                geometry=geom,
                contact_states=states,
                contact_calibration=posterior.scales(),
                sequence_t=seq,
                noise=noise,
                c_pidm=1.0,
            )
            ag = _gradient_vector(A, parameters)
            bg = _gradient_vector(B, parameters)
            an = _gradient_norm(ag)
            bn = _gradient_norm(bg)
            rows_B.append(
                {
                    "batch": b,
                    "timestep": k,
                    "A": float(A.detach()),
                    "B": float(B.detach()),
                    "A_norm": an,
                    "B_norm": bn,
                    "ratio": bn / an if an else None,
                    "cosine": _gradient_cosine(ag, bg),
                }
            )
            del ag, bg, A, B, metrics

    summary_B = summarize_ratios(
        [r["ratio"] for r in rows_B],
        [r["cosine"] for r in rows_B],
        [r["A_norm"] for r in rows_B],
        [r["B_norm"] for r in rows_B],
    )

    # Verify direct autograd scaling on Perspective B (batch 0, timestep 0)
    captions, lengths, latent, geom, states, noise = batches[0]
    c_test_B = summary_B["selected_coefficient"]
    seq0 = torch.full((len(lengths),), 0, device=device, dtype=torch.long)
    seed_all(cfg["seed"] + 3000)
    _, B_scaled_B, _, _ = model.differentiable_physics_proxy(
        latent,
        captions,
        lengths // 4,
        decoder=lambda z: ae.decode_for_valid_lengths(z, lengths // 4),
        mean=mean,
        std=std,
        geometry=geom,
        contact_states=states,
        contact_calibration=posterior.scales(),
        sequence_t=seq0,
        noise=noise,
        c_pidm=c_test_B,
    )
    bn_scaled_B = _gradient_norm(_gradient_vector(B_scaled_B, parameters))
    scale_rel_err_B = abs(bn_scaled_B - c_test_B * rows_B[0]["B_norm"]) / max(c_test_B * rows_B[0]["B_norm"], 1e-12)

    return {
        "label": label,
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "parameter_count": sum(p.numel() for p in parameters),
        "perspective_A_actual_training": {
            "summary": summary_A,
            "direct_autograd_scale_rel_err": float(scale_rel_err_A),
            "records": rows_A,
        },
        "perspective_B_matched_timestep": {
            "summary": summary_B,
            "direct_autograd_scale_rel_err": float(scale_rel_err_B),
            "records": rows_B,
        },
    }


def parse_historical_logs(training_jsonl_path, c_pidm_applied):
    rows = []
    for line in Path(training_jsonl_path).read_text().splitlines():
        d = json.loads(line)
        if "gradient_diagnostics" not in d:
            continue
        gd = d["gradient_diagnostics"]["term_group_gradients"]
        an = float(gd["A"]["generator"]["norm"])
        bn_c = float(gd["B"]["generator"]["norm"])
        bn_c1 = bn_c / c_pidm_applied
        cos = float(d["gradient_diagnostics"]["generator_gradient_cosines"]["A_vs_B"])
        rows.append(
            {
                "step": int(d["step"]),
                "physics_timesteps": d["physics_timesteps"],
                "A_norm": an,
                "B_norm_applied": bn_c,
                "B_norm_c1_inferred": bn_c1,
                "ratio_applied": bn_c / an if an else None,
                "ratio_c1_inferred": bn_c1 / an if an else None,
                "cosine_A_B": cos,
            }
        )
    summary = summarize_ratios(
        [r["ratio_c1_inferred"] for r in rows],
        [r["cosine_A_B"] for r in rows],
        [r["A_norm"] for r in rows],
        [r["B_norm_c1_inferred"] for r in rows],
    )
    summary["applied_c_pidm"] = c_pidm_applied
    summary["ratio_applied_median"] = float(np.median([r["ratio_applied"] for r in rows]))
    summary["ratio_applied_max"] = float(np.max([r["ratio_applied"] for r in rows]))
    return {"summary": summary, "records": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default="/disk4/jaehoon/pidm_timestep_recovery_20261218/J3/training_config.json",
    )
    ap.add_argument(
        "--checkpoint-1000",
        default="/disk4/jaehoon/pidm_timestep_recovery_20261218/J3/checkpoint_001000.pt",
    )
    ap.add_argument(
        "--training-jsonl",
        default="/disk4/jaehoon/pidm_timestep_recovery_20261218/J3/training.jsonl",
    )
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(args.config).read_text())
    device = torch.device(args.device)

    init_res = run_model_diagnostics(cfg, None, device, "initialization")
    step1000_res = run_model_diagnostics(cfg, args.checkpoint_1000, device, "step_1000")
    hist_res = parse_historical_logs(args.training_jsonl, float(cfg["c_pidm"]))

    out = {
        "c_pidm_applied": float(cfg["c_pidm"]),
        "initialization": init_res,
        "step_1000": step1000_res,
        "perspective_C_historical_logs": hist_res,
    }
    out_file = OUT_DIR / "stage2_calibration.json"
    out_file.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
