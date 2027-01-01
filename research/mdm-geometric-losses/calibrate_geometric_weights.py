#!/usr/bin/env python
"""Measure MDM geometric-loss gradient scales on a frozen corrected-run checkpoint."""
import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.AE import AE_models
from models.MARDM import MARDM_models
from utils.datasets import Text2MotionDataset
from utils.train_utils import cosine_schedule, get_mask_subset_prob, lengths_to_mask, uniform
from utils.motion_process import recover_from_ric


def checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def forward_details(model, latents, captions, lengths):
    """Mirror MARDM.forward_loss while retaining token losses and SiT timesteps."""
    latents = latents.permute(0, 2, 1)
    batch, seq, dim = latents.shape
    device = latents.device
    valid = lengths_to_mask(lengths, seq)
    latents = torch.where(valid.unsqueeze(-1), latents, torch.zeros_like(latents))
    target_flat = latents.detach().clone().reshape(batch * seq, dim)
    input_latents = latents.clone()
    cond = model.encode_text(captions)
    rand_time = uniform((batch,), device=device)
    rand_mask_probs = cosine_schedule(rand_time)
    n_masked = (seq * rand_mask_probs).round().clamp(min=1)
    permutation = torch.rand((batch, seq), device=device).argsort(dim=-1)
    token_mask = permutation < n_masked.unsqueeze(-1)
    token_mask &= valid
    random_mask = get_mask_subset_prob(token_mask, 0.1)
    noise = torch.randn_like(input_latents)
    input_latents = torch.where(random_mask.unsqueeze(-1), noise, input_latents)
    learned_mask = get_mask_subset_prob(token_mask & ~random_mask, 0.88)
    input_latents = torch.where(learned_mask.unsqueeze(-1), model.mask_latent.repeat(batch, seq, 1), input_latents)
    hidden = model(input_latents, cond, ~valid, force_mask=False)

    selected = token_mask.reshape(batch * seq)
    target = target_flat.repeat(model.diffmlps_batch_mul, 1)
    hidden = hidden.reshape(batch * seq, -1).repeat(model.diffmlps_batch_mul, 1)
    target = target[selected.repeat(model.diffmlps_batch_mul)]
    hidden = hidden[selected.repeat(model.diffmlps_batch_mul)]

    transport = model.DiffMLPs.train_diffusion
    original_sample = transport.sample
    captured = {}

    def capture_sample(x1):
        t, x0, clean = original_sample(x1)
        captured["t"] = t.detach()
        return t, x0, clean

    transport.sample = capture_sample
    try:
        terms = transport.training_losses(model.DiffMLPs.net, target, {"c": hidden})
    finally:
        transport.sample = original_sample

    n_selected = int(token_mask.sum().item())
    replicas = []
    for replica in range(model.diffmlps_batch_mul):
        clean_latents = target_flat.clone()
        clean_latents[selected] = terms["pred_clean"][replica * n_selected:(replica + 1) * n_selected]
        replicas.append(clean_latents.view(batch, seq, dim))
    return terms["loss"], terms["pred_clean"], torch.stack(replicas), token_mask, captured["t"]


def decoded_geometry(ae, predicted_latents, motion, foot_contact, lengths, mean, std):
    replicas, batch, latent_length, latent_dim = predicted_latents.shape
    frames = motion.shape[1]
    decoded = ae.decode(predicted_latents.reshape(replicas * batch, latent_length, latent_dim).permute(0, 2, 1))
    decoded = decoded.reshape(replicas, batch, frames, -1)
    mean = torch.as_tensor(mean, dtype=decoded.dtype, device=decoded.device).view(1, 1, 1, -1)
    std = torch.as_tensor(std, dtype=decoded.dtype, device=decoded.device).view(1, 1, 1, -1)
    predicted = decoded * std + mean
    target = motion.unsqueeze(0).expand(replicas, -1, -1, -1) * std + mean
    pred_xyz = recover_from_ric(predicted.reshape(replicas * batch, frames, -1), 22)
    target_xyz = recover_from_ric(target.reshape(replicas * batch, frames, -1), 22)
    pred_xyz = pred_xyz.reshape(replicas, batch, frames, 22, 3)
    target_xyz = target_xyz.reshape(replicas, batch, frames, 22, 3)
    valid = torch.arange(frames, device=decoded.device).view(1, frames) < lengths.view(-1, 1)
    return decoded, pred_xyz, target_xyz, valid


def geometry_objectives(pred_xyz, target_xyz, valid, token_group_mask, foot_contact):
    replicas, batch, frames = pred_xyz.shape[:3]
    selected_frames = token_group_mask.repeat_interleave(4, dim=2)[:, :, :frames]
    pos_mask = (valid.unsqueeze(0) & selected_frames).unsqueeze(-1).unsqueeze(-1)
    vel_mask = (valid[:, 1:] & valid[:, :-1]).unsqueeze(0) & (
        selected_frames[:, :, 1:] | selected_frames[:, :, :-1]
    )
    pos_error = (pred_xyz - target_xyz).square()
    pos = (pos_error * pos_mask).sum() / (pos_mask.sum().clamp_min(1) * 22 * 3)
    pred_vel = pred_xyz[:, :, 1:] - pred_xyz[:, :, :-1]
    target_vel = target_xyz[:, :, 1:] - target_xyz[:, :, :-1]
    vel_mask = vel_mask.unsqueeze(-1).unsqueeze(-1)
    vel = ((pred_vel - target_vel).square() * vel_mask).sum() / (vel_mask.sum().clamp_min(1) * 22 * 3)
    labels = foot_contact.to(device=pred_xyz.device) > 0.5
    contact = labels[:, 1:] & labels[:, :-1]
    contact_mask = contact.unsqueeze(0) & (
        (valid[:, 1:] & valid[:, :-1]).unsqueeze(0).unsqueeze(-1)
    ) & (selected_frames[:, :, 1:] | selected_frames[:, :, :-1]).unsqueeze(-1)
    feet = pred_xyz.index_select(3, torch.tensor([7, 10, 8, 11], device=pred_xyz.device))
    displacement = feet[:, :, 1:] - feet[:, :, :-1]
    contact_mask = contact_mask.unsqueeze(-1)
    foot = (displacement.square() * contact_mask).sum() / (contact_mask.sum().clamp_min(1) * 3)
    return {"pos": pos, "vel": vel, "foot": foot}


def gradient_stats(loss, parameters, reference=None, retain_graph=True):
    grads = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    squared = loss.new_zeros((), dtype=torch.float64)
    dot = loss.new_zeros((), dtype=torch.float64)
    reference_sq = loss.new_zeros((), dtype=torch.float64)
    for grad, ref in zip(grads, reference if reference is not None else [None] * len(grads)):
        if grad is None:
            continue
        g = grad.detach().to(torch.float64)
        squared += (g * g).sum()
        if ref is not None:
            dot += (g * ref).sum()
            reference_sq += (ref * ref).sum()
    norm = squared.sqrt()
    if reference is None:
        return norm, grads
    ref_norm = reference_sq.sqrt()
    cosine = dot / (norm * ref_norm).clamp_min(1e-30)
    return norm, norm / ref_norm.clamp_min(1e-30), cosine


def process_batch(batch, model, ae, mean, std, device, parameters):
    captions, motion, lengths, contacts = batch
    motion = motion.to(device=device, dtype=torch.float32)
    lengths = lengths.to(device=device, dtype=torch.long)
    contacts = contacts.to(device=device, dtype=torch.float32)
    with torch.no_grad():
        latents = ae.encode(motion)
    losses, pred_clean, predicted_latents, token_mask, timesteps = forward_details(
        model, latents, captions, lengths // 4)
    decoded, pred_xyz, target_xyz, valid = decoded_geometry(
        ae, predicted_latents, motion, contacts, lengths, mean, std)
    replicas, batch_size, seq = predicted_latents.shape[:3]
    t_bins = torch.clamp((timesteps * 5).long(), max=4)
    token_bins = torch.full((replicas, batch_size, seq), -1, device=device, dtype=torch.long)
    selected = token_mask
    for replica in range(replicas):
        token_bins[replica][selected] = t_bins.view(replicas, -1)[replica]

    objectives = {"native": losses.mean()}
    masks = {"all": token_bins >= 0}
    for bin_id in range(5):
        mask = token_bins == bin_id
        if mask.any():
            masks[f"t{bin_id}"] = mask
            objectives[f"native_t{bin_id}"] = losses[t_bins == bin_id].mean()
    geo_by_group = {}
    for group, mask in masks.items():
        geo_by_group[group] = geometry_objectives(pred_xyz, target_xyz, valid, mask, contacts)
    for group in masks:
        for key in ("pos", "vel", "foot"):
            objectives[f"{key}_{group}"] = geo_by_group[group][key]

    rows = []
    # The native reference is calculated once per group; retain only its gradients.
    reference_grads = {}
    group_names = ["all"] + [f"t{i}" for i in range(5) if f"t{i}" in masks]
    for group in group_names:
        native_loss = objectives["native" if group == "all" else f"native_{group}"]
        norm, grads = gradient_stats(native_loss, parameters, retain_graph=True)
        reference_grads[group] = [None if g is None else g.detach() for g in grads]
        rows.append({"group": group, "objective": "native", "gradient_norm": float(norm.cpu()),
                     "ratio": 1.0, "cosine": 1.0})
        for aux in ("pos", "vel", "foot"):
            aux_norm, ratio, cosine = gradient_stats(
                objectives[f"{aux}_{group}"], parameters, reference_grads[group], retain_graph=True)
            rows.append({"group": group, "objective": aux, "gradient_norm": float(aux_norm.cpu()),
                         "ratio": float(ratio.cpu()), "cosine": float(cosine.cpu())})
        del reference_grads[group]
    return rows


def summarize(rows):
    summary = {}
    for group in sorted({row["group"] for row in rows}, key=lambda x: (x != "all", x)):
        summary[group] = {}
        group_rows = [r for r in rows if r["group"] == group]
        for objective in ("native", "pos", "vel", "foot"):
            values = [r for r in group_rows if r["objective"] == objective]
            entry = {}
            for field in ("gradient_norm", "ratio", "cosine"):
                data = np.asarray([r[field] for r in values], dtype=np.float64)
                entry[field] = {f"p{p}": float(np.percentile(data, p)) for p in (10, 25, 50, 75, 90, 95)}
            entry["negative_cosine_fraction"] = float(np.mean(np.asarray([r["cosine"] for r in values]) < 0))
            summary[group][objective] = entry
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-dir", default="/disk4/jaehoon")
    parser.add_argument("--output-dir", default="results/mdm_geometric_losses/calibrated")
    parser.add_argument("--calibration-batches", type=int, default=12)
    parser.add_argument("--verification-batches", type=int, default=8)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Calibration requires a visible CUDA GPU; refusing CPU substitution.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(3407); np.random.seed(3407); torch.manual_seed(3407); torch.cuda.manual_seed_all(3407)
    device = torch.device("cuda")
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(args.dataset_dir) / "HumanML3D"
    mean = np.load(dataset_dir / "Mean.npy"); std = np.load(dataset_dir / "Std.npy")
    dataset = Text2MotionDataset(mean, std, dataset_dir / "train.txt", "t2m",
        dataset_dir / "new_joint_vecs", dataset_dir / "texts", 4, 196, 20,
        evaluation=False, return_foot_contact=True)
    loader = DataLoader(dataset, batch_size=64, drop_last=True, num_workers=4, shuffle=True)

    ae = AE_models["AE_Model"](input_width=67)
    ae_ckpt = torch.load("/disk2/janine/mardm_geometric_losses_clean_endpoint_20270101/checkpoints/t2m/AE/model/latest.tar",
                         map_location="cpu", weights_only=False)
    ae.load_state_dict(ae_ckpt["ae"]); ae.to(device).eval().requires_grad_(False)
    model = MARDM_models["MARDM-SiT-XL"](ae_dim=ae.output_emb_width, cond_mode="text")
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(raw["mardm"], strict=False)
    if unexpected or any(not key.startswith("clip_model.") for key in missing):
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.to(device).train()
    parameters = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("clip_model.")]
    for p in ae.parameters():
        assert not p.requires_grad

    all_rows = []
    for index, batch in enumerate(loader):
        if index >= args.calibration_batches + args.verification_batches:
            break
        rows = process_batch(batch, model, ae, mean, std, device, parameters)
        section = "calibration" if index < args.calibration_batches else "verification"
        for row in rows:
            row["section"] = section; row["batch"] = index
        all_rows.extend(rows)
        print(f"{section} batch {index + 1} complete", flush=True)

    with open(output_dir / "gradient_statistics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["section", "batch", "group", "objective", "gradient_norm", "ratio", "cosine"])
        writer.writeheader(); writer.writerows(all_rows)

    calibration = [r for r in all_rows if r["section"] == "calibration"]
    verification = [r for r in all_rows if r["section"] == "verification"]
    cal_summary = summarize(calibration); ver_summary = summarize(verification)
    ratio_vel = cal_summary["all"]["vel"]["ratio"]["p50"]
    ratio_foot = cal_summary["all"]["foot"]["ratio"]["p50"]
    lambdas = {"lambda_pos": 0.0, "lambda_vel": 0.2 / ratio_vel, "lambda_foot": 0.2 / ratio_foot}
    for key, objective in (("lambda_vel", "vel"), ("lambda_foot", "foot")):
        verified = ver_summary["all"][objective]["ratio"]["p50"] * lambdas[key]
        lambdas[f"{key}_verified_median_weighted_gradient_ratio"] = verified
    verification_weighted = {}
    for group in ver_summary:
        verification_weighted[group] = {}
        for objective, weight_key in (("pos", None), ("vel", "lambda_vel"), ("foot", "lambda_foot")):
            weight = 0.0 if weight_key is None else lambdas[weight_key]
            ratios = np.asarray([row["ratio"] * weight for row in verification
                                 if row["group"] == group and row["objective"] == objective])
            verification_weighted[group][objective] = {
                f"p{p}": float(np.percentile(ratios, p)) for p in (10, 25, 50, 75, 90, 95)
            }
    dispersion = {}
    outliers = {}
    for objective in ("pos", "vel", "foot"):
        stats = cal_summary["all"][objective]["ratio"]
        dispersion[objective] = stats["p90"] / max(stats["p10"], 1e-30)
        median = stats["p50"]
        outliers[objective] = [
            {"batch": row["batch"], "ratio": row["ratio"]}
            for row in calibration if row["group"] == "all" and row["objective"] == objective
            and (row["ratio"] > median * 10 or row["ratio"] < median / 10)
        ]
    usable = all(np.isfinite(value) and value > 1e-12 for value in (ratio_vel, ratio_foot))
    usable = usable and np.isfinite(lambdas["lambda_vel"]) and np.isfinite(lambdas["lambda_foot"])
    usable = usable and max(lambdas["lambda_vel"], lambdas["lambda_foot"]) <= 1000
    usable = usable and max(dispersion["vel"], dispersion["foot"]) <= 20
    report = {
        "checkpoint": str(checkpoint_path), "checkpoint_sha256": checksum(checkpoint_path),
        "checkpoint_update": int(raw.get("total_it", -1)), "architecture": "MARDM-SiT-XL",
        "trainable_parameter_count": int(sum(p.numel() for p in parameters)),
        "autoencoder_frozen": True, "optimizer_updates": 0,
        "calibration_batches": args.calibration_batches, "verification_batches": args.verification_batches,
        "timestep_bins": ["[0,.2)", "[.2,.4)", "[.4,.6)", "[.6,.8)", "[.8,1]"],
        "target_gradient_ratio": 0.2, "weights": lambdas,
        "calibration_usable": bool(usable),
        "calibration_summary": cal_summary, "verification_summary": ver_summary,
        "verification_weighted_gradient_ratios": verification_weighted,
        "ratio_p90_to_p10": dispersion, "extreme_batch_outliers": outliers,
        "stability_checks": {
            "ratio_ge_100": {obj: sum(r["objective"] == obj and r["group"] == "all" and r["ratio"] >= 100 for r in calibration)
                             for obj in ("vel", "foot")},
            "negative_cosine_fraction": {obj: cal_summary["all"][obj]["negative_cosine_fraction"] for obj in ("vel", "foot")},
        },
        "notes": "Weights derive only from the calibration split. Verification uses separate training batches. No optimizer step was performed.",
    }
    with open(output_dir / "calibration.json", "w") as f:
        json.dump(report, f, indent=2); f.write("\n")
    print(json.dumps({"weights": lambdas, "checkpoint_update": report["checkpoint_update"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
