"""Continuously Anchored World Displacement (CAWD) representation for 67D motions.

Boundary-free, nonredundant, exact-invertible transformation preserving [B, T, 67] shape
without internal block anchors or periodic boundary resets.

For each non-root joint (and analogously root height without d):
  Forward:
    y[t] = q[t+1] - q[t] + d[t] - lam * q[t+1],  t = 0 .. T-2
    y[T-1] = -lam * q[T-1]
  Inverse:
    q[T-1] = -y[T-1] / lam
    q[t] = (1 - lam) * q[t+1] + d[t] - y[t],     t = T-2 .. 0
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from utils.bwdr import JOINTS_NON_ROOT, POSE_DIM, rotate_yaw

DEFAULT_LAMBDA = 0.10

_UPPER_DECAY_CACHE: Dict[Tuple[int, float, torch.dtype, torch.device], torch.Tensor] = {}


def _upper_decay_matrix(T: int, lam: float, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Upper-triangular matrix U[t, k] = (1 - lam)**(k - t) for k >= t, else 0."""
    key = (T, float(lam), dtype, device)
    cached = _UPPER_DECAY_CACHE.get(key)
    if cached is not None:
        return cached
    idx = torch.arange(T, device=device)
    diff = idx.unsqueeze(0) - idx.unsqueeze(1)  # k - t
    mask = diff >= 0
    alpha = 1.0 - float(lam)
    U = torch.where(mask, torch.pow(torch.tensor(alpha, dtype=dtype, device=device), diff.clamp(min=0).to(dtype)), torch.zeros((), dtype=dtype, device=device))
    _UPPER_DECAY_CACHE[key] = U
    return U


def _normalize_lengths(
    lengths: Optional[torch.Tensor], batch_size: int, total_frames: int, device: torch.device
) -> Optional[torch.Tensor]:
    if lengths is None:
        return None
    l_t = torch.as_tensor(lengths, device=device, dtype=torch.long)
    if l_t.shape != (batch_size,):
        raise ValueError(f"lengths must have shape ({batch_size},), got {tuple(l_t.shape)}")
    if torch.any(l_t < 0) or torch.any(l_t > total_frames):
        raise ValueError("lengths must satisfy 0 <= length <= T")
    return l_t


def ric_to_cawd(
    x: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
    lam: float = DEFAULT_LAMBDA,
) -> torch.Tensor:
    """Convert unnormalized canonical 67D RIC features ``[..., T, 67]`` to CAWD."""
    if x.shape[-1] != POSE_DIM:
        raise ValueError(f"Expected last dim {POSE_DIM}, got {x.shape[-1]}")
    if not (0.0 < lam <= 1.0):
        raise ValueError(f"lam must be in (0, 1], got {lam}")
    squeeze_batch = x.ndim == 2
    x_in = x.unsqueeze(0) if squeeze_batch else x
    orig_shape = x_in.shape
    T = orig_shape[-2]
    x_flat = x_in.reshape(-1, T, POSE_DIM)
    B = x_flat.shape[0]
    l_t = _normalize_lengths(lengths, B, T, x_in.device)

    idx = torch.arange(T, device=x_in.device).unsqueeze(0)
    if l_t is not None:
        valid_mask = idx < l_t.unsqueeze(1)
        is_term = (idx == (l_t.unsqueeze(1) - 1)) & valid_mask
        x_flat = x_flat * valid_mask.unsqueeze(-1).to(x_flat.dtype)
    else:
        valid_mask = None
        is_term = idx == (T - 1)

    aa = torch.cat((x_flat.new_zeros((B, 1)), torch.cumsum(x_flat[..., 0], dim=-1)), dim=-1)
    d3 = x_flat.new_zeros((B, T, 3))
    d3[..., 0] = x_flat[..., 1]
    d3[..., 2] = x_flat[..., 2]
    d = rotate_yaw(d3, aa[..., 1:])

    local = x_flat[..., 4:].reshape(B, T, JOINTS_NON_ROOT, 3)
    q = rotate_yaw(local, aa[..., :-1].unsqueeze(-1))
    h = x_flat[..., 3]

    # Outgoing transitions for t = 0 .. T-2
    y_h = x_flat.new_zeros((B, T))
    y_q = x_flat.new_zeros((B, T, JOINTS_NON_ROOT, 3))
    if T > 1:
        y_h[:, :-1] = (h[:, 1:] - h[:, :-1]) - lam * h[:, 1:]
        y_q[:, :-1] = (q[:, 1:] - q[:, :-1]) + d[:, :-1, None, :] - lam * q[:, 1:]

    # Terminal coordinate y[T-1] = -lam * q[T-1] (respecting per-sample valid length)
    y_h = torch.where(is_term, -lam * h, y_h)
    y_q = torch.where(is_term[:, :, None, None], -lam * q, y_q)

    y = torch.cat(
        (
            x_flat[..., :1],
            d[..., [0, 2]],
            y_h.unsqueeze(-1),
            y_q.reshape(B, T, JOINTS_NON_ROOT * 3),
        ),
        dim=-1,
    )
    if valid_mask is not None:
        y = y * valid_mask.unsqueeze(-1).to(y.dtype)
    y = y.reshape(orig_shape)
    return y.squeeze(0) if squeeze_batch else y


def _cawd_decode_components(
    y: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
    lam: float = DEFAULT_LAMBDA,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if y.shape[-1] != POSE_DIM:
        raise ValueError(f"Expected last dim {POSE_DIM}, got {y.shape[-1]}")
    if not (0.0 < lam <= 1.0):
        raise ValueError(f"lam must be in (0, 1], got {lam}")
    T = y.shape[-2]
    y_flat = y.reshape(-1, T, POSE_DIM)
    B = y_flat.shape[0]
    l_t = _normalize_lengths(lengths, B, T, y.device)

    idx = torch.arange(T, device=y.device).unsqueeze(0)
    if l_t is not None:
        valid_mask = idx < l_t.unsqueeze(1)
        is_term = (idx == (l_t.unsqueeze(1) - 1)) & valid_mask
        y_flat = y_flat * valid_mask.unsqueeze(-1).to(y_flat.dtype)
    else:
        valid_mask = None
        is_term = idx == (T - 1)

    aa = torch.cat((y_flat.new_zeros((B, 1)), torch.cumsum(y_flat[..., 0], dim=-1)), dim=-1)
    d = y_flat.new_zeros((B, T, 3))
    d[..., 0] = y_flat[..., 1]
    d[..., 2] = y_flat[..., 2]

    y_h = y_flat[..., 3]
    y_q = y_flat[..., 4:].reshape(B, T, JOINTS_NON_ROOT, 3)

    # rhs[t] = d[t] - y[t] for outgoing edges t < L-1; rhs[L-1] = -y[L-1] / lam for terminal frame
    rhs_h = torch.where(is_term, -y_h / lam, -y_h)
    rhs_q = torch.where(is_term[:, :, None, None], -y_q / lam, d[:, :, None, :] - y_q)
    if valid_mask is not None:
        rhs_h = rhs_h * valid_mask.to(rhs_h.dtype)
        rhs_q = rhs_q * valid_mask[:, :, None, None].to(rhs_q.dtype)

    U = _upper_decay_matrix(T, lam, y_flat.dtype, y_flat.device)
    h = torch.matmul(rhs_h, U.t())
    q = torch.einsum("tk,bkjc->btjc", U, rhs_q)
    return aa, d, h, q, valid_mask


def cawd_to_ric(
    y: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
    lam: float = DEFAULT_LAMBDA,
) -> torch.Tensor:
    """Convert unnormalized 67D CAWD features ``[..., T, 67]`` back to canonical 67D RIC."""
    squeeze_batch = y.ndim == 2
    y_in = y.unsqueeze(0) if squeeze_batch else y
    orig_shape = y_in.shape
    T = orig_shape[-2]
    B_flat = int(torch.tensor(orig_shape[:-2]).prod().item()) if len(orig_shape) > 2 else 1

    aa, d, h, q, valid_mask = _cawd_decode_components(y_in, lengths=lengths, lam=lam)
    y_flat = y_in.reshape(B_flat, T, POSE_DIM)
    ric_xz = rotate_yaw(d, -aa[..., 1:])[..., [0, 2]]
    ric_local = rotate_yaw(q, -aa[..., :-1].unsqueeze(-1)).reshape(B_flat, T, JOINTS_NON_ROOT * 3)
    x = torch.cat((y_flat[..., :1], ric_xz, h.unsqueeze(-1), ric_local), dim=-1)
    if valid_mask is not None:
        x = x * valid_mask.unsqueeze(-1).to(x.dtype)
    x = x.reshape(orig_shape)
    return x.squeeze(0) if squeeze_batch else x


def cawd_to_world_joints(
    y: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
    lam: float = DEFAULT_LAMBDA,
) -> torch.Tensor:
    """Recover 22 world-space joints ``[..., T, 22, 3]`` directly from unnormalized CAWD."""
    squeeze_batch = y.ndim == 2
    y_in = y.unsqueeze(0) if squeeze_batch else y
    orig_shape = y_in.shape

    _, d, h, q, valid_mask = _cawd_decode_components(y_in, lengths=lengths, lam=lam)
    B_flat = d.shape[0]
    root_xz = torch.cumsum(torch.cat((d.new_zeros((B_flat, 1, 3)), d[:, :-1, :]), dim=1), dim=1)
    root = torch.stack((root_xz[..., 0], h, root_xz[..., 2]), dim=-1)
    p = q.clone()
    p[..., 0] = p[..., 0] + root[..., 0:1]
    p[..., 2] = p[..., 2] + root[..., 2:3]
    world = torch.cat((root.unsqueeze(-2), p), dim=-2)
    if valid_mask is not None:
        world = world * valid_mask.unsqueeze(-1).unsqueeze(-1).to(world.dtype)
    world = world.reshape(orig_shape[:-1] + (JOINTS_NON_ROOT + 1, 3))
    return world.squeeze(0) if squeeze_batch else world


class CAWDNormalizer(nn.Module):
    """Z-normalizer treating outgoing frames (0..L-2) and terminal frame (L-1) separately."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        mean_t = torch.as_tensor(mean, dtype=torch.float32)
        std_t = torch.as_tensor(std, dtype=torch.float32)
        if mean_t.shape != (2, POSE_DIM) or std_t.shape != (2, POSE_DIM):
            raise ValueError(f"Expected shape (2, {POSE_DIM}) for [outgoing, terminal] stats")
        self.register_buffer("mean", mean_t)
        self.register_buffer("std", std_t.clamp(min=1e-6))

    def _term_mask(self, T: int, device: torch.device, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        idx = torch.arange(T, device=device)
        if lengths is None:
            return (idx == (T - 1)).unsqueeze(0)
        l_t = lengths.unsqueeze(1)
        return (idx.unsqueeze(0) == (l_t - 1)) & (idx.unsqueeze(0) < l_t)

    def normalize(self, y: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        squeeze_batch = y.ndim == 2
        y_in = y.unsqueeze(0) if squeeze_batch else y
        T = y_in.shape[-2]
        is_term = self._term_mask(T, y_in.device, lengths=lengths).unsqueeze(-1)
        mean = torch.where(is_term, self.mean[1], self.mean[0])
        std = torch.where(is_term, self.std[1], self.std[0])
        out = (y_in - mean) / std
        if lengths is not None:
            valid = (torch.arange(T, device=y_in.device).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(-1)
            out = out * valid.to(out.dtype)
        return out.squeeze(0) if squeeze_batch else out

    def denormalize(self, y_norm: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        squeeze_batch = y_norm.ndim == 2
        y_in = y_norm.unsqueeze(0) if squeeze_batch else y_norm
        T = y_in.shape[-2]
        is_term = self._term_mask(T, y_in.device, lengths=lengths).unsqueeze(-1)
        mean = torch.where(is_term, self.mean[1], self.mean[0])
        std = torch.where(is_term, self.std[1], self.std[0])
        out = y_in * std + mean
        if lengths is not None:
            valid = (torch.arange(T, device=y_in.device).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(-1)
            out = out * valid.to(out.dtype)
        return out.squeeze(0) if squeeze_batch else out
