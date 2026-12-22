"""Convert a pre-composition contact checkpoint to the current model layout."""
import argparse
from pathlib import Path

import torch


OBSERVATION_PARAMETERS = {
    "raw_air_mean",
    "raw_air_sd",
    "raw_contact_sd",
    "raw_flat_pitch_sd",
    "other_pitch_mean",
    "raw_other_pitch_sd",
    "raw_stick_sd",
    "raw_slide_increment",
    "raw_free_increment",
}


def convert_state_dict(state_dict):
    converted = {}
    for name, value in state_dict.items():
        if name in {"smpl_cov", "smpl_chol"}:
            continue
        if name in OBSERVATION_PARAMETERS:
            name = f"observation_likelihood.{name}"
        converted[name] = value
    return converted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    arguments = parser.parse_args()

    checkpoint = torch.load(arguments.source, map_location="cpu", weights_only=True)
    if "state_dict" in checkpoint:
        checkpoint["state_dict"] = convert_state_dict(checkpoint["state_dict"])
    else:
        checkpoint = convert_state_dict(checkpoint)
    torch.save(checkpoint, arguments.destination)


if __name__ == "__main__":
    main()