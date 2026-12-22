"""Train the contact posterior, then distill its text-conditioned prior."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from models.foot_contact import ContactModel
from models.foot_contact.chain import chain_log_partition, exact_edge_marginals


DEFAULT_DATA_DIR = Path("/disk3/jaehoon/full_dataset_contact_20261221")
DEFAULT_CALIBRATION = Path(
    "/disk3/jaehoon/region_balanced_contact_20261221/A_stage1_3407.pt"
)
DEFAULT_CHECKPOINT_DIR = Path("/disk3/jaehoon/contact_model_20261223")
RESULTS_DIR = Path(__file__).resolve().parent / "results" / "contact_model"
OBSERVATION_PARAMETERS = (
    "raw_air_mean",
    "raw_air_sd",
    "raw_contact_sd",
    "raw_flat_pitch_sd",
    "other_pitch_mean",
    "raw_other_pitch_sd",
    "raw_stick_sd",
    "raw_slide_increment",
    "raw_free_increment",
)
BATCH_SIZE = 64
STAGE1_MAX_EPOCHS = 20
STAGE1_MIN_EPOCHS = 5
STAGE1_PATIENCE = 4
STAGE1_LR = 1e-3
STAGE2_MAX_EPOCHS = 15
STAGE2_MIN_EPOCHS = 4
STAGE2_PATIENCE = 3
STAGE2_LR = 5e-4


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data(data_dir):
    splits = {
        name: torch.load(data_dir / f"{name}_data.pt", map_location="cpu", weights_only=False)
        for name in ("train", "val", "test")
    }
    sources = {
        name: {motion["src"] for motion in split["motions"]}
        for name, split in splits.items()
    }
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sources[first] & sources[second]
        if overlap:
            raise ValueError(f"source leakage between {first} and {second}: {len(overlap)} IDs")
    captions = torch.load(data_dir / "caption_embs.pt", map_location="cpu", weights_only=False)
    return splits, captions["text_embs_fp16"], {
        name: {"motions": len(split["motions"]), "sources": len(sources[name])}
        for name, split in splits.items()
    }


def make_entries(split, epoch=None):
    entries = []
    for motion_index, pairs in enumerate(split["pairs"]):
        if not pairs:
            continue
        pair_index = 0 if epoch is None else (epoch + motion_index) % len(pairs)
        caption_id, start, end, _, _ = pairs[pair_index]
        for side in (0, 1):
            entries.append((motion_index, side, caption_id, start, end))
    return entries


def make_batches(entries, seed):
    rng = np.random.default_rng(seed)
    lengths = [entry[4] - entry[3] for entry in entries]
    order = np.argsort(np.asarray(lengths) + rng.uniform(-3.0, 3.0, len(entries)))
    batches = [order[start:start + BATCH_SIZE].tolist()
               for start in range(0, len(order), BATCH_SIZE)]
    rng.shuffle(batches)
    return batches


def collate_batch(motions, caption_embeddings, entries, indices, device):
    selected = [entries[index] for index in indices]
    batch_size = len(selected)
    frames = max(end - start for _, _, _, start, end in selected)
    ankle = torch.zeros(batch_size, frames, 3)
    toe = torch.zeros_like(ankle)
    lengths = torch.empty(batch_size, dtype=torch.long)
    sides = torch.empty(batch_size, dtype=torch.long)
    caption_ids = torch.empty(batch_size, dtype=torch.long)
    for row, (motion_index, side, caption_id, start, end) in enumerate(selected):
        motion = motions[motion_index]
        ankle_key, toe_key = (("la", "lt") if side == 0 else ("ra", "rt"))
        length = end - start
        ankle[row, :length] = motion[ankle_key][start:end]
        toe[row, :length] = motion[toe_key][start:end]
        lengths[row] = length
        sides[row] = side
        caption_ids[row] = caption_id
    text = caption_embeddings[caption_ids].to(device=device, dtype=torch.float32)
    return ankle.to(device), toe.to(device), lengths.to(device), sides.to(device), text


def marginal_distillation_loss(teacher_node, teacher_edge, student_init, student_edge, lengths):
    valid_edges = torch.arange(teacher_edge.shape[1], device=lengths.device)[None] < (
        lengths[:, None] - 1
    )
    initial_nll = -(teacher_node[:, 0].detach() * student_init).sum(-1)
    transition_nll = -(teacher_edge.detach() * student_edge).sum((-1, -2))
    return (initial_nll + (transition_nll * valid_edges).sum(-1)).mean()


@torch.no_grad()
def evaluate_stage1(model, data, entries, batches, captions, device):
    model.eval()
    total_nll = 0.0
    total_sequences = 0
    total_frames = 0
    for indices in batches:
        ankle, toe, lengths, sides, text = collate_batch(
            data["motions"], captions, entries, indices, device
        )
        geometry = model.smpl_mean[sides]
        frame, edge_likelihood = model.observation_likelihood.compatibility(
            ankle, toe, geometry, lengths
        )
        initial, edge = model.contact_prior(text, geometry, sides, ankle.shape[1])
        nll = -chain_log_partition(initial, frame, edge + edge_likelihood, lengths)
        total_nll += nll.sum().item()
        total_sequences += len(indices)
        total_frames += lengths.sum().item()
    return total_nll / total_sequences, total_nll / total_frames


@torch.no_grad()
def evaluate_stage2(model, teacher, data, entries, batches, captions, device):
    model.eval()
    total_loss = 0.0
    total_sequences = 0
    total_frames = 0
    for indices in batches:
        ankle, toe, lengths, sides, text = collate_batch(
            data["motions"], captions, entries, indices, device
        )
        geometry = teacher.smpl_mean[sides]
        frame, edge_likelihood = teacher.observation_likelihood.compatibility(
            ankle, toe, geometry, lengths
        )
        teacher_init, teacher_edge = teacher.contact_prior(
            text, geometry, sides, ankle.shape[1]
        )
        teacher_node, teacher_transition = exact_edge_marginals(
            teacher_init, frame, teacher_edge + edge_likelihood, lengths
        )
        student_init, student_edge = model.contact_prior(
            text, geometry, sides, ankle.shape[1]
        )
        loss = marginal_distillation_loss(
            teacher_node, teacher_transition, student_init, student_edge, lengths
        )
        total_loss += loss.item() * len(indices)
        total_sequences += len(indices)
        total_frames += lengths.sum().item()
    sequence_loss = total_loss / total_sequences
    return sequence_loss, total_loss / total_frames


def save_best(model, path, stage, epoch, sequence_loss, frame_loss, seed):
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save({
        "state_dict": state,
        "stage": stage,
        "epoch": epoch,
        "val_sequence_loss": sequence_loss,
        "val_frame_loss": frame_loss,
        "seed": seed,
    }, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--calibration-checkpoint", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    torch.set_num_threads(4)
    seed_everything(args.seed)
    device = torch.device(args.device)
    splits, captions, split_counts = load_data(args.data_dir)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    calibration = torch.load(args.calibration_checkpoint, map_location="cpu", weights_only=True)
    calibration_state = calibration.get("state_dict", calibration)
    model = ContactModel().to(device)
    with torch.no_grad():
        for name in OBSERVATION_PARAMETERS:
            model.observation_likelihood.get_parameter(name).copy_(calibration_state[name].to(device))
    for parameter in model.observation_likelihood.parameters():
        parameter.requires_grad_(False)
    prior_parameters = list(model.contact_prior.parameters())
    train_entries = make_entries(splits["train"], epoch=0)
    val_entries = make_entries(splits["val"])
    val_batches = make_batches(val_entries, seed=0)

    history = {
        "seed": args.seed,
        "config": {
            "batch_size": BATCH_SIZE,
            "stage1_max_epochs": STAGE1_MAX_EPOCHS,
            "stage1_min_epochs": STAGE1_MIN_EPOCHS,
            "stage1_patience": STAGE1_PATIENCE,
            "stage1_learning_rate": STAGE1_LR,
            "stage2_max_epochs": STAGE2_MAX_EPOCHS,
            "stage2_min_epochs": STAGE2_MIN_EPOCHS,
            "stage2_patience": STAGE2_PATIENCE,
            "stage2_learning_rate": STAGE2_LR,
        },
        "data_dir": str(args.data_dir),
        "calibration_checkpoint": str(args.calibration_checkpoint),
        "split_counts": split_counts,
        "train_sequences_per_epoch": len(train_entries),
        "fixed_observation_scales": {
            name: float(value.detach().cpu())
            for name, value in model.observation_likelihood.scales().items()
        },
        "stage1": [],
        "stage2": [],
    }

    stage1_path = args.checkpoint_dir / "contact_posterior_best.pt"
    stage1_optimizer = torch.optim.AdamW(prior_parameters, lr=STAGE1_LR, weight_decay=0.0)
    best_stage1 = float("inf")
    bad_epochs = 0
    for epoch in range(STAGE1_MAX_EPOCHS):
        model.train()
        epoch_entries = make_entries(splits["train"], epoch=epoch)
        batches = make_batches(epoch_entries, args.seed + epoch * 97)
        loss_sum = 0.0
        sequence_count = 0
        for indices in batches:
            ankle, toe, lengths, sides, text = collate_batch(
                splits["train"]["motions"], captions, epoch_entries, indices, device
            )
            geometry = model.smpl_mean[sides]
            frame, edge_likelihood = model.observation_likelihood.compatibility(
                ankle, toe, geometry, lengths
            )
            initial, edge = model.contact_prior(text, geometry, sides, ankle.shape[1])
            loss = -chain_log_partition(initial, frame, edge + edge_likelihood, lengths).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite Stage I loss at epoch {epoch + 1}")
            stage1_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior_parameters, 5.0)
            stage1_optimizer.step()
            loss_sum += loss.item() * len(indices)
            sequence_count += len(indices)

        train_loss = loss_sum / sequence_count
        val_sequence, val_frame = evaluate_stage1(
            model, splits["val"], val_entries, val_batches, captions, device
        )
        improved = val_sequence < best_stage1 - 1e-3
        if improved:
            best_stage1 = val_sequence
            bad_epochs = 0
            save_best(model, stage1_path, "posterior", epoch + 1, val_sequence, val_frame, args.seed)
            history["best_stage1"] = {
                "epoch": epoch + 1,
                "val_sequence_loss": val_sequence,
                "val_frame_loss": val_frame,
            }
        else:
            bad_epochs += 1
        history["stage1"].append({
            "epoch": epoch + 1,
            "train_sequence_loss": train_loss,
            "val_sequence_loss": val_sequence,
            "val_frame_loss": val_frame,
        })
        print(f"Stage I {epoch + 1:02d}: train={train_loss:.4f} val={val_sequence:.4f}", flush=True)
        if epoch + 1 >= STAGE1_MIN_EPOCHS and bad_epochs >= STAGE1_PATIENCE:
            break

    best_checkpoint = torch.load(stage1_path, map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["state_dict"], strict=True)
    teacher = ContactModel().to(device).eval()
    teacher.load_state_dict(best_checkpoint["state_dict"], strict=True)
    teacher.requires_grad_(False)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.contact_prior.parameters():
        parameter.requires_grad_(True)

    stage2_path = args.checkpoint_dir / "contact_prior_best.pt"
    stage2_optimizer = torch.optim.Adam(model.contact_prior.parameters(), lr=STAGE2_LR)
    best_stage2 = float("inf")
    bad_epochs = 0
    for epoch in range(STAGE2_MAX_EPOCHS):
        model.train()
        epoch_entries = make_entries(splits["train"], epoch=100 + epoch)
        batches = make_batches(epoch_entries, args.seed + 20000 + epoch * 131)
        loss_sum = 0.0
        sequence_count = 0
        for indices in batches:
            ankle, toe, lengths, sides, text = collate_batch(
                splits["train"]["motions"], captions, epoch_entries, indices, device
            )
            geometry = teacher.smpl_mean[sides]
            with torch.no_grad():
                frame, edge_likelihood = teacher.observation_likelihood.compatibility(
                    ankle, toe, geometry, lengths
                )
                teacher_init, teacher_edge = teacher.contact_prior(
                    text, geometry, sides, ankle.shape[1]
                )
                teacher_node, teacher_transition = exact_edge_marginals(
                    teacher_init, frame, teacher_edge + edge_likelihood, lengths
                )
            student_init, student_edge = model.contact_prior(
                text, geometry, sides, ankle.shape[1]
            )
            loss = marginal_distillation_loss(
                teacher_node, teacher_transition, student_init, student_edge, lengths
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite Stage II loss at epoch {epoch + 1}")
            stage2_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.contact_prior.parameters(), 1.0)
            stage2_optimizer.step()
            loss_sum += loss.item() * len(indices)
            sequence_count += len(indices)

        train_loss = loss_sum / sequence_count
        val_sequence, val_frame = evaluate_stage2(
            model, teacher, splits["val"], val_entries, val_batches, captions, device
        )
        improved = val_sequence < best_stage2 - 1e-3
        if improved:
            best_stage2 = val_sequence
            bad_epochs = 0
            save_best(model, stage2_path, "prior", epoch + 1, val_sequence, val_frame, args.seed)
            history["best_stage2"] = {
                "epoch": epoch + 1,
                "val_sequence_loss": val_sequence,
                "val_frame_loss": val_frame,
            }
        else:
            bad_epochs += 1
        history["stage2"].append({
            "epoch": epoch + 1,
            "train_sequence_loss": train_loss,
            "val_sequence_loss": val_sequence,
            "val_frame_loss": val_frame,
        })
        print(f"Stage II {epoch + 1:02d}: train={train_loss:.4f} val={val_sequence:.4f}", flush=True)
        if epoch + 1 >= STAGE2_MIN_EPOCHS and bad_epochs >= STAGE2_PATIENCE:
            break

    history["checkpoints"] = {
        "posterior": {
            "path": str(stage1_path),
            "sha256": hashlib.sha256(stage1_path.read_bytes()).hexdigest(),
        },
        "prior": {
            "path": str(stage2_path),
            "sha256": hashlib.sha256(stage2_path.read_bytes()).hexdigest(),
        },
    }
    (RESULTS_DIR / "training.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Saved best checkpoints to {args.checkpoint_dir}", flush=True)


if __name__ == "__main__":
    main()