"""Distill the separate Eq. (129) text/geometry contact deployment prior."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from ..inference import load_deployment_prior
from ..prior import ContactMarkovPrior
from ..p3_conditioner import P3PosteriorConditioner
from .dataset import collate, encode_captions, load_rows
from .train import sha256_file


def eligible_ids(data_root, split, count, seed):
    data_root = Path(data_root)
    ids = [line.strip() for line in (data_root / f"{split}.txt").read_text().splitlines() if line.strip()]
    randomizer = np.random.default_rng(seed)
    randomizer.shuffle(ids)
    selected = []
    for clip_id in ids:
        path = data_root / "new_joints" / f"{clip_id}.npy"
        if not path.is_file():
            continue
        joints = np.load(path, mmap_mode="r")
        if joints.ndim != 3 or joints.shape[1:] != (22, 3) or len(joints) < 4:
            continue
        try:
            from .dataset import captions_for
            captions_for(data_root, clip_id)
        except (FileNotFoundError, IndexError):
            continue
        selected.append(clip_id)
        if count and len(selected) >= count:
            break
    if count and len(selected) != count:
        raise RuntimeError(f"{split}: requested {count} eligible clips, found {len(selected)}")
    return selected


def batch_rows(rows, indices, embeddings, device):
    return collate(rows, indices, embeddings, device)


def distillation_loss(posterior, deployment_prior, batch, geometry_draws, generator=None):
    """Monte Carlo Eq. (129) expected NLL under the frozen posterior contact chains."""
    with torch.no_grad():
        q_mu, q_chol = posterior.geometry_encoder(
            batch["ankle"], batch["toe"], batch["lengths"], batch["sides"]
        )
        noise = torch.randn((geometry_draws, *q_mu.shape), device=q_mu.device,
                            dtype=q_mu.dtype, generator=generator)
        geometries = q_mu[None] + torch.einsum("bij,nbj->nbi", q_chol, noise)

    total = batch["ankle"].new_zeros(())
    batch_size, frames = batch["ankle"].shape[:2]
    text = batch["text"]
    sides = batch["sides"]
    lengths = batch["lengths"]
    valid_edges = torch.arange(max(0, frames - 1), device=lengths.device)[None] < (lengths[:, None] - 1)
    for geometry in geometries:
        with torch.no_grad():
            frame, edge_ll = posterior.compatibility(
                batch["ankle"], batch["toe"], geometry, lengths
            )
            teacher_init, teacher_edge = posterior.contact_prior(text, geometry, sides, frames)
            from ..chain import exact_edge_marginals
            gamma, xi = exact_edge_marginals(teacher_init, frame, teacher_edge + edge_ll, lengths)
        prior_init, prior_edge = deployment_prior(text, geometry, sides, frames)
        initial_nll = -(gamma[:, 0] * prior_init).sum(-1)
        transition_nll = -(xi * prior_edge).sum((-1, -2))
        total = total + (initial_nll + (transition_nll * valid_edges).sum(-1)).mean()
    return total / geometry_draws


def run_epoch(posterior, prior, rows, embeddings, batch_size, geometry_draws,
              device, optimizer=None, seed=0):
    training = optimizer is not None
    prior.train(training)
    order = np.arange(len(rows))
    if training:
        np.random.default_rng(seed).shuffle(order)
    losses = []
    generator = torch.Generator(device=device).manual_seed(seed)
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size].tolist()
        batch = batch_rows(rows, indices, embeddings, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        if training:
            loss = distillation_loss(posterior, prior, batch, geometry_draws, generator)
        else:
            with torch.no_grad():
                loss = distillation_loss(posterior, prior, batch, geometry_draws, generator)
        if training:
            loss.backward()
            optimizer.step()
        losses.append((float(loss.detach().cpu()), len(indices)))
    return float(sum(value * count for value, count in losses) /
                 max(1, sum(count for _, count in losses)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--p3-checkpoint", required=True)
    parser.add_argument("--p3-config", default="configs/physmard_p3_scheme2_adaptation.json")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--train-clips", type=int, default=512, help="0 selects all eligible official train clips")
    parser.add_argument("--validation-clips", type=int, default=128, help="0 selects all eligible validation clips")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-feet", type=int, default=32)
    parser.add_argument("--geometry-draws", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args(argv)
    data_root, run_dir = Path(args.dataset_root), Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)

    p3 = P3PosteriorConditioner(args.p3_checkpoint, args.p3_config, device)
    posterior = p3.posterior
    train_ids = eligible_ids(data_root, "train", args.train_clips, args.seed)
    validation_ids = eligible_ids(data_root, "val", args.validation_clips, args.seed + 1)
    train_rows, train_captions = load_rows(data_root, train_ids)
    validation_rows, validation_captions = load_rows(data_root, validation_ids)
    captions = list(dict.fromkeys(train_captions + validation_captions))
    vectors = encode_captions(captions, str(device))
    embeddings = {clip_id: vectors[caption] for clip_id, caption in
                  zip(train_ids + validation_ids, train_captions + validation_captions)}
    prior = ContactMarkovPrior().to(device)
    optimizer = torch.optim.AdamW(prior.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    manifest = {
        "method": "Eq. (129) deployment-prior distillation from frozen P3 contact marginals",
        "posterior_adaptation": "P3 label-free adaptation (weak_path_likelihood_weight=0)",
        "posterior_contact_prior_role": "teacher prior used only to compute the fitted posterior",
        "deployment_prior_role": "separate ContactMarkovPrior trained to distill P3 posterior marginals",
        "p3_checkpoint_sha256": p3.checkpoint_sha256,
        "dataset_root": str(data_root), "train_ids": train_ids, "validation_ids": validation_ids,
        "test_split_opened": False, "geometry_draws": args.geometry_draws,
        "epochs": args.epochs, "batch_feet": args.batch_feet,
        "learning_rate": args.learning_rate, "device": str(device),
        "objective": "posterior expected negative log deployment-prior probability (Eq. 129)",
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    history, best = [], float("inf")
    for epoch in range(args.epochs):
        train_loss = run_epoch(posterior, prior, train_rows, embeddings, args.batch_feet,
                               args.geometry_draws, device, optimizer, args.seed + epoch)
        validation_loss = run_epoch(posterior, prior, validation_rows, embeddings, args.batch_feet,
                                    args.geometry_draws, device, seed=args.seed + 10000 + epoch)
        record = {"epoch": epoch + 1, "train_expected_nll": train_loss,
                  "validation_expected_nll": validation_loss}
        history.append(record)
        if validation_loss < best:
            best = validation_loss
            torch.save({"prior": prior.state_dict(), "epoch": epoch + 1,
                        "manifest_sha256": sha256_file(manifest_path)},
                       run_dir / "deployment_prior_best.pt")
        (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(json.dumps({"run_dir": str(run_dir), "best_validation_expected_nll": best,
                      "checkpoint": str(run_dir / "deployment_prior_best.pt")}, indent=2))


if __name__ == "__main__":
    main()
