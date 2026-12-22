"""Evaluate contact checkpoints on HumanML3D and held-out UnderPressure data."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.foot_contact import ContactModel
from models.foot_contact.chain import chain_log_partition, chain_marginals, exact_edge_marginals
from models.foot_contact.geometry import FREE, classify_contact_transitions
from models.foot_contact.likelihood import ObservationLikelihood
from convert_contact_checkpoint import convert_state_dict
from train_contact import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_DATA_DIR,
    RESULTS_DIR,
    OBSERVATION_PARAMETERS,
    collate_batch,
    load_data,
    make_batches,
    make_entries,
    marginal_distillation_loss,
)


DEFAULT_UNDERPRESSURE = Path(
    "/disk3/jaehoon/underpressure_supervised_20261220/dataset_20hz.pt"
)
DEFAULT_REFERENCE_DIR = Path("/disk3/jaehoon/full_dataset_frozen_20261221")
FPS = 20.0


def classification_metrics(truth, prediction, classes):
    truth = np.asarray(truth, dtype=np.int64)
    prediction = np.asarray(prediction, dtype=np.int64)
    confusion = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(confusion, (truth, prediction), 1)
    true_positive = np.diag(confusion)
    precision = true_positive / np.maximum(confusion.sum(axis=0), 1)
    recall = true_positive / np.maximum(confusion.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "accuracy": float(true_positive.sum() / max(confusion.sum(), 1)),
        "precision_by_class": precision.tolist(),
        "recall_by_class": recall.tolist(),
        "f1_by_class": f1.tolist(),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": confusion.tolist(),
        "samples": int(confusion.sum()),
    }


def grounded_metrics(truth, prediction):
    scores = classification_metrics(truth, prediction, 2)
    scores["airborne_precision"] = scores["precision_by_class"][0]
    scores["airborne_recall"] = scores["recall_by_class"][0]
    scores["airborne_f1"] = scores["f1_by_class"][0]
    scores["grounded_precision"] = scores["precision_by_class"][1]
    scores["grounded_recall"] = scores["recall_by_class"][1]
    scores["grounded_f1"] = scores["f1_by_class"][1]
    return scores


def state_regions(states):
    return np.where(states == 0, 0, np.where(states <= 2, 1, 2))


@torch.no_grad()
def evaluate_humanml(posterior, prior, data, captions, device):
    entries = make_entries(data)
    batches = make_batches(entries, seed=0)
    posterior_states = []
    prior_states = []
    reference_transitions = []
    predicted_transitions = []
    total_nll = 0.0
    total_sequences = 0
    total_frames = 0
    total_distillation = 0.0
    total_tv = 0.0

    posterior.eval()
    prior.eval()
    for indices in batches:
        ankle, toe, lengths, sides, text = collate_batch(
            data["motions"], captions, entries, indices, device
        )
        geometry = posterior.smpl_mean[sides]
        frame, edge_likelihood = posterior.observation_likelihood.compatibility(
            ankle, toe, geometry, lengths
        )
        teacher_init, teacher_edge = posterior.contact_prior(
            text, geometry, sides, ankle.shape[1]
        )
        student_init, student_edge = prior.contact_prior(
            text, geometry, sides, ankle.shape[1]
        )
        posterior_node, posterior_transition = exact_edge_marginals(
            teacher_init, frame, teacher_edge + edge_likelihood, lengths
        )
        prior_frame = torch.zeros_like(frame)
        prior_node, _ = chain_marginals(
            student_init, prior_frame, student_edge, lengths
        )
        sequence_nll = -chain_log_partition(
            teacher_init, frame, teacher_edge + edge_likelihood, lengths
        )
        total_nll += sequence_nll.sum().item()
        total_distillation += marginal_distillation_loss(
            posterior_node, posterior_transition, student_init, student_edge, lengths
        ).item() * len(indices)
        valid = torch.arange(ankle.shape[1], device=device)[None] < lengths[:, None]
        total_tv += (
            0.5 * (posterior_node - prior_node).abs().sum(-1) * valid
        ).sum().item()
        total_sequences += len(indices)
        total_frames += lengths.sum().item()

        posterior_map = posterior_node.argmax(-1)
        prior_map = prior_node.argmax(-1)
        for row, length in enumerate(lengths.tolist()):
            posterior_states.append(posterior_map[row, :length].cpu().numpy())
            prior_states.append(prior_map[row, :length].cpu().numpy())
            if length > 1:
                reference = posterior_map[row, :length]
                prediction = prior_map[row, :length]
                reference_transitions.extend(
                    classify_contact_transitions(reference[:-1], reference[1:]).cpu().tolist()
                )
                predicted_transitions.extend(
                    classify_contact_transitions(prediction[:-1], prediction[1:]).cpu().tolist()
                )

    reference = np.concatenate(posterior_states)
    prediction = np.concatenate(prior_states)
    binary = grounded_metrics(reference != 0, prediction != 0)
    regional = classification_metrics(state_regions(reference), state_regions(prediction), 3)
    seven_state = classification_metrics(reference, prediction, 7)
    transition_reference = np.asarray(reference_transitions, dtype=np.int64)
    transition_prediction = np.asarray(predicted_transitions, dtype=np.int64)
    transition_scores = classification_metrics(transition_reference, transition_prediction, 3)
    grounded_transition = transition_reference != FREE
    predicted_grounded = transition_prediction != FREE
    covered_transition = grounded_transition & predicted_grounded
    transition_scores["classes"] = ["sticking", "sliding", "free"]
    transition_scores["sticking_vs_sliding"] = {
        "reference_grounded_transitions": int(grounded_transition.sum()),
        "predicted_grounded_coverage": float(
            covered_transition.sum() / max(grounded_transition.sum(), 1)
        ),
        "conditional_accuracy": float(
            (transition_reference[covered_transition] == transition_prediction[covered_transition]).mean()
        ) if covered_transition.any() else 0.0,
        "confusion_matrix": classification_metrics(
            transition_reference[covered_transition],
            transition_prediction[covered_transition],
            2,
        )["confusion_matrix"],
    }

    return {
        "label_source": "Stage-I posterior MAP pseudo-labels; not independent ground truth",
        "posterior_test_nll_per_sequence": total_nll / total_sequences,
        "posterior_test_nll_per_frame": total_nll / total_frames,
        "prior_cross_entropy_to_posterior_per_sequence": total_distillation / total_sequences,
        "posterior_prior_state_marginal_tv": total_tv / total_frames,
        "grounded_vs_airborne_posterior_prior_agreement": binary,
        "regional_posterior_prior_agreement": regional,
        "seven_state_posterior_prior_agreement": seven_state,
        "transition_posterior_prior_agreement": transition_scores,
        "test_sequences": total_sequences,
        "test_frames": total_frames,
    }


def timing_errors(truth, prediction):
    onset_errors = []
    offset_errors = []
    missed_onsets = 0
    missed_offsets = 0
    true_onsets = np.flatnonzero((truth[1:] == 1) & (truth[:-1] == 0))
    pred_onsets = np.flatnonzero((prediction[1:] == 1) & (prediction[:-1] == 0))
    true_offsets = np.flatnonzero((truth[1:] == 0) & (truth[:-1] == 1))
    pred_offsets = np.flatnonzero((prediction[1:] == 0) & (prediction[:-1] == 1))
    for event, candidates, errors in (
        (true_onsets, pred_onsets, onset_errors),
        (true_offsets, pred_offsets, offset_errors),
    ):
        missed = 0
        for frame in event:
            if len(candidates):
                errors.append(float(np.min(np.abs(candidates - frame)) / FPS))
            else:
                missed += 1
        if errors is onset_errors:
            missed_onsets = missed
        else:
            missed_offsets = missed
    return {
        "onset_mae_seconds": float(np.mean(onset_errors)) if onset_errors else None,
        "offset_mae_seconds": float(np.mean(offset_errors)) if offset_errors else None,
        "true_onsets": int(len(true_onsets)),
        "true_offsets": int(len(true_offsets)),
        "unmatched_onsets": missed_onsets,
        "unmatched_offsets": missed_offsets,
    }


@torch.no_grad()
def evaluate_underpressure(likelihood, geometry_buffer, windows, device):
    windows = [window for window in windows if window["subject"] in {"S8", "S9", "S10"}]
    ankle = torch.stack([window["ankle"] for window in windows]).to(device)
    toe = torch.stack([window["toe"] for window in windows]).to(device)
    sides = torch.tensor([window["side"] for window in windows], device=device)
    lengths = torch.tensor([window["len"] for window in windows], device=device)
    masks = torch.stack([window["mask"] for window in windows]).to(device)
    categories = torch.stack([window["cat"] for window in windows]).to(device)
    front = torch.stack([window["front"] for window in windows]).to(device)
    back = torch.stack([window["back"] for window in windows]).to(device)
    geometry = geometry_buffer[sides]
    frame, edge_likelihood = likelihood.compatibility(ankle, toe, geometry, lengths)
    batch_size, frames = ankle.shape[:2]
    initial = torch.full((batch_size, 7), -np.log(7.0), device=device)
    edge = torch.full((batch_size, frames - 1, 7, 7), -np.log(7.0), device=device)
    posterior, _ = exact_edge_marginals(initial, frame, edge + edge_likelihood, lengths)
    compatibility_mass = (posterior * masks.float()).sum(-1)
    p_air = posterior[..., 0]
    p_grounded = 1.0 - p_air
    p_flat = posterior[..., 1:3].sum(-1)
    p_anterior = posterior[..., 3:7].sum(-1)
    truth_binary = (front | back).long()
    prediction_binary = (p_grounded >= 0.5).long()
    category_array = categories.cpu().numpy()
    binary_mask = category_array != 4
    regional_mask = np.isin(category_array, (0, 1, 2))
    truth_region = categories.cpu().numpy()[regional_mask]
    regional_probabilities = torch.stack((p_air, p_flat, p_anterior), dim=-1).cpu().numpy()
    prediction_region = regional_probabilities[regional_mask].argmax(-1)
    p_grounded_np = p_grounded.cpu().numpy()
    truth_binary_np = truth_binary.cpu().numpy()
    prediction_binary_np = prediction_binary.cpu().numpy()

    subject_metrics = {}
    for subject in sorted({window["subject"] for window in windows}):
        rows = np.asarray([window["subject"] == subject for window in windows])
        mask = binary_mask[rows]
        subject_metrics[subject] = grounded_metrics(
            truth_binary_np[rows][mask], prediction_binary_np[rows][mask]
        )

    def summarize(indices):
        rows = np.zeros(len(windows), dtype=bool)
        rows[indices] = True
        selected_binary = rows[:, None] & binary_mask
        selected_region = rows[:, None] & regional_mask
        truth = truth_binary_np[selected_binary]
        prediction = prediction_binary_np[selected_binary]
        probabilities = p_grounded_np[selected_binary]
        binary_scores = grounded_metrics(truth, prediction)
        binary_scores["prevalence"] = float(truth.mean())
        binary_scores["brier"] = float(np.mean((probabilities - truth) ** 2))
        binary_scores["compatibility_mass"] = float(compatibility_mass[rows].mean().item())
        region_scores = classification_metrics(
            categories.cpu().numpy()[selected_region],
            regional_probabilities[selected_region].argmax(-1),
            3,
        )
        region_scores["classes"] = ["unloaded", "flat", "anterior_only"]
        timing = []
        for row in np.flatnonzero(rows):
            length = int(lengths[row])
            gt = truth_binary_np[row, :length]
            pred = prediction_binary_np[row, :length]
            timing.append(timing_errors(gt, pred))
        onset_values = [value["onset_mae_seconds"] for value in timing if value["onset_mae_seconds"] is not None]
        offset_values = [value["offset_mae_seconds"] for value in timing if value["offset_mae_seconds"] is not None]
        return {
            "windows": int(rows.sum()),
            "frames_with_independent_binary_labels": int(selected_binary.sum()),
            "grounded_vs_airborne": binary_scores,
            "regional_3class": region_scores,
            "transition_timing": {
                "onset_mae_seconds": float(np.mean(onset_values)) if onset_values else None,
                "offset_mae_seconds": float(np.mean(offset_values)) if offset_values else None,
                "onsets": int(sum(value["true_onsets"] for value in timing)),
                "offsets": int(sum(value["true_offsets"] for value in timing)),
                "unmatched_onsets": int(sum(value["unmatched_onsets"] for value in timing)),
                "unmatched_offsets": int(sum(value["unmatched_offsets"] for value in timing)),
            },
            "seven_state": {
                "accuracy": None,
                "macro_f1": None,
                "reason": "Moticon masks constrain state groups; they do not annotate individual seven-state labels.",
                "mean_allowed_state_mass": binary_scores["compatibility_mass"],
            },
            "sticking_vs_sliding": {
                "accuracy": None,
                "reason": "Plantar pressure does not independently identify sticking versus sliding.",
            },
        }

    all_rows = np.arange(len(windows))
    level_rows = np.asarray([index for index, window in enumerate(windows) if not window["is_stairs"]])
    return {
        "ground_truth_source": "measured Moticon front/back pressure contacts; not posterior-derived",
        "subjects": sorted({window["subject"] for window in windows}),
        "test_only_subject_split": {"train": ["S1", "S2", "S3", "S4", "S5"], "dev": ["S6", "S7"], "test": ["S8", "S9", "S10"]},
        "level_ground": summarize(level_rows),
        "all_surfaces": summarize(all_rows),
        "per_subject_binary": subject_metrics,
        "text_prior": {
            "evaluated": False,
            "reason": "UnderPressure has no natural-language captions; no text was fabricated.",
        },
    }


def load_reference_likelihood(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    likelihood = ObservationLikelihood().to(device).eval()
    with torch.no_grad():
        for name, parameter in likelihood.named_parameters():
            parameter.copy_(state[name].to(device))
    return likelihood


def plot_losses(training_path, output_path):
    training = json.loads(training_path.read_text())
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, stage, title in zip(axes, ("stage1", "stage2"), ("Posterior", "Prior distillation")):
        records = training[stage]
        epochs = [record["epoch"] for record in records]
        axis.plot(epochs, [record["train_sequence_loss"] for record in records], label="train")
        axis.plot(epochs, [record["val_sequence_loss"] for record in records], label="validation")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss per foot sequence")
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--underpressure-data", type=Path, default=DEFAULT_UNDERPRESSURE)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    splits, captions, split_counts = load_data(args.data_dir)

    posterior = ContactModel().to(device).eval()
    prior = ContactModel().to(device).eval()
    stage1 = torch.load(args.checkpoint_dir / "contact_posterior_best.pt", map_location=device, weights_only=True)
    stage2 = torch.load(args.checkpoint_dir / "contact_prior_best.pt", map_location=device, weights_only=True)
    posterior.load_state_dict(stage1["state_dict"], strict=True)
    prior.load_state_dict(stage2["state_dict"], strict=True)
    if any(
        not torch.equal(
            stage1["state_dict"][f"observation_likelihood.{name}"],
            stage2["state_dict"][f"observation_likelihood.{name}"],
        )
        for name in OBSERVATION_PARAMETERS
    ):
        raise ValueError("Stage II changed a frozen observation parameter")
    humanml = evaluate_humanml(posterior, prior, splits["test"], captions, device)

    reference_stage1 = torch.load(
        args.reference_dir / "C_frozen_stage1_best_3407.pt",
        map_location=device,
        weights_only=True,
    )
    reference_stage2 = torch.load(
        args.reference_dir / "C_frozen_stage2_best_3407.pt",
        map_location=device,
        weights_only=True,
    )
    reference_posterior = ContactModel().to(device).eval()
    reference_prior = ContactModel().to(device).eval()
    reference_posterior.load_state_dict(
        convert_state_dict(reference_stage1["state_dict"]), strict=True
    )
    reference_prior.load_state_dict(
        convert_state_dict(reference_stage2["state_dict"]), strict=True
    )
    reference_humanml = evaluate_humanml(
        reference_posterior, reference_prior, splits["test"], captions, device
    )

    underpressure = torch.load(args.underpressure_data, map_location="cpu", weights_only=False)
    test_windows = underpressure["test"]
    external = {
        "new_frozen_observation_likelihood": evaluate_underpressure(
            posterior.observation_likelihood, posterior.smpl_mean, test_windows, device
        ),
    }
    references = {}
    for name in ("C_frozen_stage1_best_3407.pt", "C_frozen_stage2_best_3407.pt"):
        reference_likelihood = load_reference_likelihood(args.reference_dir / name, device)
        references[name] = evaluate_underpressure(
            reference_likelihood, posterior.smpl_mean, test_windows, device
        )

    training_path = RESULTS_DIR / "training.json"
    if not training_path.exists():
        raise FileNotFoundError(f"training log not found: {training_path}")
    plot_losses(training_path, RESULTS_DIR / "loss_curves.png")
    results = {
        "humanml3d_test": humanml,
        "previous_validated_humanml3d_test": reference_humanml,
        "underpressure_external_test": external,
        "previous_validated_checkpoint_comparison": {
            "checkpoints": list(references),
            "protocol": "Uniform seven-state chain prior, matching the prior UnderPressure evaluation; text prior is not scoreable without captions.",
            "results": references,
        },
        "data_splits": split_counts,
        "independent_ground_truth_note": "Only UnderPressure sensor masks are independent labels. HumanML3D seven-state and transition scores compare the Stage-II prior to Stage-I posterior pseudo-labels.",
    }
    (RESULTS_DIR / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()