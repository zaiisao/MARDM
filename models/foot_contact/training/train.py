"""Standalone fit and validation entry point for the manuscript contact posterior."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from ..geometry import load_support_geometry
from ..posterior import ManuscriptContactPosterior, weak_contact_states
from ..prior import weak_path_counts
from .dataset import (
    collate,
    encode_captions,
    feature_statistics,
    load_rows,
    select_ids,
    text_embeddings_by_clip,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def initialize_contact_prior(model, rows, anatomical_mean, device):
    """Initialize Markov logits with add-one counts from reference weak states."""
    paths, lengths = [], []
    for row in rows:
        ankle = torch.as_tensor(row["ankle"], dtype=torch.float32, device=device)[None]
        toe = torch.as_tensor(row["toe"], dtype=torch.float32, device=device)[None]
        lengths = torch.tensor([len(row["ankle"])], dtype=torch.long, device=device)
        side = row["side_id"]
        geometry = anatomical_mean[side:side + 1].to(device)
        path = weak_contact_states(ankle, toe, lengths, geometry)[0].cpu()
        paths.append(path)
        lengths.append(len(path))
    initial_counts, transition_counts = weak_path_counts(paths, lengths, 7)
    initial_log_probs = initial_counts.log().log_softmax(dim=0)
    transition_log_probs = transition_counts.log().log_softmax(dim=1)
    model.contact_prior.init_head.weight.data.zero_()
    model.contact_prior.edge_head.weight.data.zero_()
    model.contact_prior.init_head.bias.data.copy_(initial_log_probs.float())
    model.contact_prior.edge_head.bias.data.copy_(transition_log_probs.float().reshape(-1))
    return {"initial_counts_plus_one": initial_counts.tolist(),
            "transition_counts_plus_one": transition_counts.tolist()}


def _batch(rows, embeddings, indices, device):
    return collate(rows, indices, embeddings, device)


def _weak_path(model, batch):
    geometry = model.geometry_population.anatomical_mean[batch["sides"]]
    return weak_contact_states(batch["ankle"], batch["toe"], batch["lengths"], geometry)


def evaluate(model, rows, embeddings, batch_feet, device, geometry_draws, weak_weight):
    model.eval()
    sums = {"loss": 0.0, "neg_logz": 0.0, "geometry_kl": 0.0, "weak_nll": 0.0}
    count = 0
    with torch.no_grad():
        for start in range(0, len(rows), batch_feet):
            indices = list(range(start, min(start + batch_feet, len(rows))))
            batch = _batch(rows, embeddings, indices, device)
            path = _weak_path(model, batch)
            loss, details = model.posterior_terms(
                batch["ankle"], batch["toe"], batch["lengths"], batch["sides"],
                batch["text"], path, geometry_draws=geometry_draws,
                omega_weak=weak_weight,
            )
            n = len(indices)
            sums["loss"] += float(loss) * n
            for key in ("neg_logz", "geometry_kl", "weak_nll"):
                sums[key] += float(details[key].sum())
            count += n
    return {key: value / max(1, count) for key, value in sums.items()}


def save_checkpoint(path, model, optimizer, epoch, update, manifest_path):
    torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "update": update,
                "manifest_sha256": sha256_file(manifest_path)}, path)


def load_checkpoint(path, model, optimizer=None, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"], strict=True)
    if optimizer is not None and "optimizer" in saved:
        optimizer.load_state_dict(saved["optimizer"])
    return saved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--train-clips", type=int, default=512)
    parser.add_argument("--validation-clips", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-feet", type=int, default=16)
    parser.add_argument("--geometry-draws", type=int, default=4)
    parser.add_argument("--weak-path-weight", type=float, default=10.0)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args(argv)

    data_root, run_dir = Path(args.dataset_root), Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train_ids = select_ids(data_root, "train", args.train_clips, args.seed)
    validation_ids = select_ids(data_root, "val", args.validation_clips, args.seed + 1)
    train_rows, train_captions = load_rows(data_root, train_ids)
    validation_rows, validation_captions = load_rows(data_root, validation_ids)
    feature_mean, feature_sd = feature_statistics(train_rows)
    anatomy = load_support_geometry()
    anatomical_mean = torch.tensor([anatomy[side]["mean"] for side in ("left", "right")])
    anatomical_covariance = torch.tensor([anatomy[side]["covariance"] for side in ("left", "right")])

    captions = list(dict.fromkeys(train_captions + validation_captions))
    caption_vectors = encode_captions(captions, str(device))
    vectors_by_clip = {
        clip_id: caption_vectors[caption]
        for clip_id, caption in zip(train_ids + validation_ids, train_captions + validation_captions)
    }
    model = ManuscriptContactPosterior(feature_mean, feature_sd, anatomical_mean, anatomical_covariance).to(device)
    weak_counts = initialize_contact_prior(model, train_rows, anatomical_mean, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    manifest = {
        "method": "manuscript fixed-floor contact posterior; provisional P3 is not exact Eq. (86) weak supervision",
        "seed": args.seed, "train_split": "train.txt", "validation_split": "val.txt",
        "train_ids": train_ids, "validation_ids": validation_ids,
        "dataset_root": str(data_root), "text_encoder": "frozen CLIP ViT-B/32",
        "weak_path_likelihood_weight": args.weak_path_weight,
        "weak_states_initialize_markov_prior": True,
        "geometry_draws": args.geometry_draws, "batch_feet": args.batch_feet,
        "epochs": args.epochs, "optimizer": "AdamW", "learning_rate": 2e-4,
        "weight_decay": 1e-4, "weak_markov_counts_plus_one": weak_counts,
        "anatomical_geometry": anatomy,
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    (run_dir / "training_config.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    best_validation = float("inf")
    history = []
    update = 0
    epochs = min(args.epochs, 1) if args.smoke_only else args.epochs
    order_rng = np.random.default_rng(args.seed)
    for epoch in range(epochs):
        order = order_rng.permutation(len(train_rows)).tolist()
        model.train()
        losses = []
        for start in range(0, len(order), args.batch_feet):
            indices = order[start:start + args.batch_feet]
            batch = _batch(train_rows, vectors_by_clip, indices, device)
            path = _weak_path(model, batch)
            loss, _ = model.posterior_terms(
                batch["ankle"], batch["toe"], batch["lengths"], batch["sides"],
                batch["text"], path, geometry_draws=args.geometry_draws,
                omega_weak=args.weak_path_weight,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite posterior loss at update {update}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            update += 1
            losses.append(float(loss.detach()))

        validation = evaluate(model, validation_rows, vectors_by_clip, args.batch_feet,
                              device, args.geometry_draws, args.weak_path_weight)
        record = {"epoch": epoch + 1, "updates": update,
                  "train_loss": float(np.mean(losses)), "validation": validation}
        history.append(record)
        save_checkpoint(run_dir / "posterior_latest.pt", model, optimizer, epoch + 1, update, manifest_path)
        if validation["loss"] < best_validation:
            best_validation = validation["loss"]
            save_checkpoint(run_dir / "posterior_best.pt", model, optimizer, epoch + 1, update, manifest_path)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(json.dumps({"run_dir": str(run_dir), "updates": update,
                      "best_validation_loss": best_validation,
                      "weak_path_likelihood_weight": args.weak_path_weight}, indent=2))


if __name__ == "__main__":
    main()
