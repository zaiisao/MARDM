"""Representation-aware CAWD adapters for MARDM training, generation, evaluation, and physical likelihood."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from utils.cawd import (
    CAWDNormalizer,
    DEFAULT_LAMBDA,
    cawd_to_ric,
    cawd_to_world_joints,
    ric_to_cawd,
)


class CAWDAdapter(nn.Module):
    """Differentiable adapter between canonical 67D RIC, normalized CAWD, world joints, and eval space."""

    def __init__(self, stats_path: str | Path, lam: float = DEFAULT_LAMBDA):
        super().__init__()
        stats = np.load(stats_path)
        self.normalizer = CAWDNormalizer(stats["mean"], stats["std"])
        self.lam = float(lam)

    def encode_ric_to_cawd_norm(
        self, ric: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Convert unnormalized canonical RIC [B, T, 67] -> normalized CAWD [B, T, 67]."""
        y = ric_to_cawd(ric, lengths=lengths, lam=self.lam)
        return self.normalizer.normalize(y, lengths=lengths)

    def decode_cawd_norm_to_ric(
        self, cawd_norm: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Denormalize CAWD [B, T, 67] (respecting terminal stats at L-1) -> unnormalized RIC."""
        y_raw = self.normalizer.denormalize(cawd_norm, lengths=lengths)
        return cawd_to_ric(y_raw, lengths=lengths, lam=self.lam)

    def decode_cawd_norm_to_world_joints(
        self, cawd_norm: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Differentiably decode normalized CAWD [B, T, 67] -> physical world joints [B, T, 22, 3]."""
        y_raw = self.normalizer.denormalize(cawd_norm, lengths=lengths)
        return cawd_to_world_joints(y_raw, lengths=lengths, lam=self.lam)

    def decode_latents_to_world_joints(
        self,
        ae: nn.Module,
        latents: torch.Tensor,
        latent_lengths: torch.Tensor,
        frame_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode latents [B, C, N] -> (world_joints [B, T, 22, 3], cawd_norm [B, T, 67])."""
        cawd_norm = ae.decode_for_valid_lengths(latents, latent_lengths)
        # Note: ae.decode_for_valid_lengths returns [B, T_max, 67] when time-major; ensure [B, T, 67]
        if cawd_norm.shape[-1] != 67 and cawd_norm.shape[1] == 67:
            cawd_norm = cawd_norm.transpose(1, 2)
        if frame_lengths is None:
            frame_lengths = torch.as_tensor(latent_lengths, device=latents.device, dtype=torch.long) * ae.temporal_stride
        world = self.decode_cawd_norm_to_world_joints(cawd_norm, lengths=frame_lengths)
        return world, cawd_norm

    @staticmethod
    def ric_to_eval_norm(
        ric: torch.Tensor,
        eval_mean: torch.Tensor,
        eval_std: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Normalize unnormalized canonical RIC into HumanML3D evaluation space."""
        out = (ric - eval_mean[:67]) / eval_std[:67]
        if lengths is not None:
            T = ric.shape[-2]
            l_t = torch.as_tensor(lengths, device=ric.device, dtype=torch.long)
            mask = (torch.arange(T, device=ric.device).unsqueeze(0) < l_t.unsqueeze(1)).unsqueeze(-1)
            out = out * mask.to(out.dtype)
        return out
