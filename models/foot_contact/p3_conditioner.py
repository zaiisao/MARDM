"""Frozen P3 posterior adapter for motion-conditioned geometry and contact plans."""
import json
import math
from pathlib import Path

import torch

from .inference import (
    load_posterior,
    recover_world_joints,
    feet_from_world_joints,
    sample_posterior_geometry_and_states,
)


class P3PosteriorConditioner:
    """Load the label-free P3 adaptation and sample matched geometry/contact conditions."""

    def __init__(self, checkpoint, config_path, device="cpu"):
        self.checkpoint_path = Path(checkpoint)
        self.config_path = Path(config_path)
        self.config = json.loads(self.config_path.read_text())
        if self.config.get("posterior_identity") != "P3_label_free_anatomically_anchored_adaptation":
            raise ValueError("P3 config must explicitly identify the label-free adaptation")
        if self.config.get("weak_path_likelihood_weight") != 0.0:
            raise ValueError("P3 adaptation must record omega_weak=0")
        self.device = torch.device(device)
        self.posterior, self.saved_checkpoint, self.checkpoint_sha256 = load_posterior(
            self.checkpoint_path, self.device, self.config.get("posterior_checkpoint_sha256")
        )
        self.calibration_identity = self.config["calibration_identity"]
        with torch.no_grad():
            self.calibration = {key: float(value.detach().cpu())
                                for key, value in self.posterior.scales().items()}
        for key, value in self.config["physical_calibration"].items():
            if not math.isclose(self.calibration[key], float(value), rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError("P3 physical calibration differs from the bound config")

    @torch.no_grad()
    def sample(self, motion, frame_lengths, text_embedding, mean, std, generator=None):
        """Return geometry [B,12] and states [B,2,T] for normalized [B,T,67] RIC motion."""
        batch, frames, _ = motion.shape
        if text_embedding.shape[0] != batch:
            raise ValueError("P3 conditioning requires paired text and motion batches")
        joints = recover_world_joints(motion, frame_lengths, mean, std)
        ankles, toes, sides = feet_from_world_joints(joints)
        flat_ankle = ankles.reshape(batch * 2, frames, 3)
        flat_toe = toes.reshape(batch * 2, frames, 3)
        lengths = torch.as_tensor(frame_lengths, device=motion.device, dtype=torch.long)
        flat_lengths = lengths[:, None].expand(-1, 2).reshape(-1)
        text = text_embedding.repeat_interleave(2, dim=0)
        geometry, states = sample_posterior_geometry_and_states(
            self.posterior, flat_ankle, flat_toe, flat_lengths, sides, text, generator
        )
        return geometry.reshape(batch, 2, 6).reshape(batch, 12), states.reshape(batch, 2, frames)
