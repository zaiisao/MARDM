"""Blockwise World Displacement Representation (BWDR) for 67D HumanML3D/MARDM motions.

Differentiable, nonredundant, exact-invertible transformation preserving [B, T, 67] shape
aligned with MARDM's 4-frame autoencoder temporal stride.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

JOINTS_NON_ROOT = 21
POSE_DIM = 67
DEFAULT_BLOCK_SIZE = 4

_PINV_DIFF_CACHE: Dict[Tuple[int, torch.dtype, torch.device], torch.Tensor] = {}


def _pinv_diff_matrix(b: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return pseudoinverse of the (b-1, b) forward-difference matrix D."""
    key = (b, dtype, device)
    cached = _PINV_DIFF_CACHE.get(key)
    if cached is not None:
        return cached
    if b <= 1:
        inv = torch.zeros((b, 0), dtype=dtype, device=device)
    else:
        # Analytic Moore-Penrose pseudoinverse of (b-1, b) first-difference D:
        # inv[r, c] = (c + 1) / b - 1_{r <= c}, which satisfies D @ inv = I and 1^T @ inv = 0.
        r = torch.arange(b, device=device).unsqueeze(1)
        c = torch.arange(b - 1, device=device).unsqueeze(0)
        inv = ((c + 1).to(dtype) / float(b)) - (r <= c).to(dtype)
    _PINV_DIFF_CACHE[key] = inv
    return inv


def rotate_yaw(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vectors ``x`` around Y by ``-2 * a`` (world-from-RIC convention).

    Matches ``qrot(qinv(r_rot_quat), x)`` in ``utils/motion_process.py`` where
    ``r_rot_quat = [cos(a), 0, sin(a), 0]``.
    """
    c = torch.cos(2.0 * a)
    s = torch.sin(2.0 * a)
    x0 = x[..., 0]
    x1 = x[..., 1]
    x2 = x[..., 2]
    y0 = c * x0 - s * x2
    y2 = s * x0 + c * x2
    return torch.stack((y0, x1, y2), dim=-1)


def _forward_block(
    q_blk: torch.Tensor,
    h_blk: torch.Tensor,
    d_blk: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode a single block of length ``b`` and align slots (anchor at final row).

    Args:
        q_blk: [..., b, 21, 3] world-oriented root-relative positions.
        h_blk: [..., b] root heights.
        d_blk: [..., b, 3] world root displacements (only [:b-1] used for interior edges).
    Returns:
        h_out: [..., b]
        q_out: [..., b, 21, 3]
    """
    b = q_blk.shape[-3]
    inv_sqrt_b = 1.0 / math.sqrt(b)
    anchor_h = h_blk.sum(dim=-1, keepdim=True) * inv_sqrt_b
    anchor_q = q_blk.sum(dim=-3, keepdim=True) * inv_sqrt_b
    if b == 1:
        return anchor_h, anchor_q
    disp_h = h_blk[..., 1:] - h_blk[..., :-1]
    disp_q = (q_blk[..., 1:, :, :] - q_blk[..., :-1, :, :]) + d_blk[..., :-1, None, :]
    # Align slots: outgoing edge displacements in rows 0..b-2, anchor in final row b-1.
    h_out = torch.cat((disp_h, anchor_h), dim=-1)
    q_out = torch.cat((disp_q, anchor_q), dim=-3)
    return h_out, q_out


def _decode_block(
    h_blk: torch.Tensor,
    q_blk: torch.Tensor,
    d_blk: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode a single aligned block of length ``b`` back to (h, q)."""
    b = q_blk.shape[-3]
    inv_sqrt_b = 1.0 / math.sqrt(b)
    anchor_h = h_blk[..., -1:] * inv_sqrt_b
    anchor_q = q_blk[..., -1:, :, :] * inv_sqrt_b
    if b == 1:
        return anchor_h, anchor_q
    inv = _pinv_diff_matrix(b, q_blk.dtype, q_blk.device)
    disp_h = h_blk[..., :-1]
    disp_q = q_blk[..., :-1, :, :] - d_blk[..., :-1, None, :]
    h_rec = anchor_h + torch.matmul(disp_h, inv.t())
    # q_blk[..., :-1, :, :] has shape [..., b-1, J, 3]; contract b-1 with inv[b, b-1]
    q_rec = anchor_q + torch.einsum("ab,...bjc->...ajc", inv, disp_q)
    return h_rec, q_rec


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


def ric_to_bwdr(
    x: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> torch.Tensor:
    """Convert unnormalized canonical 67D RIC features ``[..., T, 67]`` to BWDR.

    Supports arbitrary leading batch dimensions (or 2D ``[T, 67]``).
    When ``lengths`` is provided (for 3D ``[B, T, 67]``), padded frames ``t >= lengths[b]``
    are zeroed and never bleed into valid blocks (including incomplete trailing blocks).
    """
    if x.shape[-1] != POSE_DIM:
        raise ValueError(f"Expected last dim {POSE_DIM}, got {x.shape[-1]}")
    squeeze_batch = x.ndim == 2
    if squeeze_batch:
        x_in = x.unsqueeze(0)
    else:
        x_in = x
    orig_shape = x_in.shape
    T = orig_shape[-2]
    x_flat = x_in.reshape(-1, T, POSE_DIM)
    B = x_flat.shape[0]
    l_t = _normalize_lengths(lengths, B, T, x_in.device)

    # Zero padded frames up front so cumsum and blocks are strictly length-isolated
    if l_t is not None:
        frame_idx = torch.arange(T, device=x_in.device).unsqueeze(0)
        valid_mask = frame_idx < l_t.unsqueeze(1)
        x_flat = x_flat * valid_mask.unsqueeze(-1).to(x_flat.dtype)

    # Cumulative yaw angles aa[..., 0..T]
    aa_tail = torch.cumsum(x_flat[..., 0], dim=-1)
    aa = torch.cat((x_flat.new_zeros((B, 1)), aa_tail), dim=-1)

    d3 = x_flat.new_zeros((B, T, 3))
    d3[..., 0] = x_flat[..., 1]
    d3[..., 2] = x_flat[..., 2]
    d = rotate_yaw(d3, aa[..., 1:])

    local = x_flat[..., 4:].reshape(B, T, JOINTS_NON_ROOT, 3)
    q = rotate_yaw(local, aa[..., :-1].unsqueeze(-1))
    h = x_flat[..., 3]

    y_h = x_flat.new_zeros((B, T))
    y_q = x_flat.new_zeros((B, T, JOINTS_NON_ROOT, 3))

    # Fast vectorized path when all sequences have identical valid length T (or lengths is None)
    all_full = l_t is None or bool(torch.all(l_t == T).item())
    if all_full:
        n_full = T // block_size
        t_full = n_full * block_size
        if n_full > 0:
            hb, qb = _forward_block(
                q[:, :t_full].reshape(B, n_full, block_size, JOINTS_NON_ROOT, 3),
                h[:, :t_full].reshape(B, n_full, block_size),
                d[:, :t_full].reshape(B, n_full, block_size, 3),
            )
            y_h[:, :t_full] = hb.reshape(B, t_full)
            y_q[:, :t_full] = qb.reshape(B, t_full, JOINTS_NON_ROOT, 3)
        if t_full < T:
            hb_tail, qb_tail = _forward_block(q[:, t_full:], h[:, t_full:], d[:, t_full:])
            y_h[:, t_full:] = hb_tail
            y_q[:, t_full:] = qb_tail
    else:
        for b_idx in range(B):
            L = int(l_t[b_idx].item())
            if L == 0:
                continue
            n_full = L // block_size
            t_full = n_full * block_size
            if n_full > 0:
                hb, qb = _forward_block(
                    q[b_idx, :t_full].reshape(n_full, block_size, JOINTS_NON_ROOT, 3),
                    h[b_idx, :t_full].reshape(n_full, block_size),
                    d[b_idx, :t_full].reshape(n_full, block_size, 3),
                )
                y_h[b_idx, :t_full] = hb.reshape(t_full)
                y_q[b_idx, :t_full] = qb.reshape(t_full, JOINTS_NON_ROOT, 3)
            if t_full < L:
                hb_tail, qb_tail = _forward_block(
                    q[b_idx, t_full:L], h[b_idx, t_full:L], d[b_idx, t_full:L]
                )
                y_h[b_idx, t_full:L] = hb_tail
                y_q[b_idx, t_full:L] = qb_tail

    y = torch.cat(
        (
            x_flat[..., :1],
            d[..., [0, 2]],
            y_h.unsqueeze(-1),
            y_q.reshape(B, T, JOINTS_NON_ROOT * 3),
        ),
        dim=-1,
    )
    if l_t is not None:
        y = y * valid_mask.unsqueeze(-1).to(y.dtype)
    y = y.reshape(orig_shape)
    return y.squeeze(0) if squeeze_batch else y


def _bwdr_decode_components(
    y: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Decode BWDR into (aa, d, h, q, valid_mask)."""
    if y.shape[-1] != POSE_DIM:
        raise ValueError(f"Expected last dim {POSE_DIM}, got {y.shape[-1]}")
    T = y.shape[-2]
    y_flat = y.reshape(-1, T, POSE_DIM)
    B = y_flat.shape[0]
    l_t = _normalize_lengths(lengths, B, T, y.device)

    valid_mask = None
    if l_t is not None:
        frame_idx = torch.arange(T, device=y.device).unsqueeze(0)
        valid_mask = frame_idx < l_t.unsqueeze(1)
        y_flat = y_flat * valid_mask.unsqueeze(-1).to(y_flat.dtype)

    aa_tail = torch.cumsum(y_flat[..., 0], dim=-1)
    aa = torch.cat((y_flat.new_zeros((B, 1)), aa_tail), dim=-1)

    d = y_flat.new_zeros((B, T, 3))
    d[..., 0] = y_flat[..., 1]
    d[..., 2] = y_flat[..., 2]

    y_h = y_flat[..., 3]
    y_q = y_flat[..., 4:].reshape(B, T, JOINTS_NON_ROOT, 3)

    h = y_flat.new_zeros((B, T))
    q = y_flat.new_zeros((B, T, JOINTS_NON_ROOT, 3))

    all_full = l_t is None or bool(torch.all(l_t == T).item())
    if all_full:
        n_full = T // block_size
        t_full = n_full * block_size
        if n_full > 0:
            hb, qb = _decode_block(
                y_h[:, :t_full].reshape(B, n_full, block_size),
                y_q[:, :t_full].reshape(B, n_full, block_size, JOINTS_NON_ROOT, 3),
                d[:, :t_full].reshape(B, n_full, block_size, 3),
            )
            h[:, :t_full] = hb.reshape(B, t_full)
            q[:, :t_full] = qb.reshape(B, t_full, JOINTS_NON_ROOT, 3)
        if t_full < T:
            hb_tail, qb_tail = _decode_block(y_h[:, t_full:], y_q[:, t_full:], d[:, t_full:])
            h[:, t_full:] = hb_tail
            q[:, t_full:] = qb_tail
    else:
        for b_idx in range(B):
            L = int(l_t[b_idx].item())
            if L == 0:
                continue
            n_full = L // block_size
            t_full = n_full * block_size
            if n_full > 0:
                hb, qb = _decode_block(
                    y_h[b_idx, :t_full].reshape(n_full, block_size),
                    y_q[b_idx, :t_full].reshape(n_full, block_size, JOINTS_NON_ROOT, 3),
                    d[b_idx, :t_full].reshape(n_full, block_size, 3),
                )
                h[b_idx, :t_full] = hb.reshape(t_full)
                q[b_idx, :t_full] = qb.reshape(t_full, JOINTS_NON_ROOT, 3)
            if t_full < L:
                hb_tail, qb_tail = _decode_block(
                    y_h[b_idx, t_full:L], y_q[b_idx, t_full:L], d[b_idx, t_full:L]
                )
                h[b_idx, t_full:L] = hb_tail
                q[b_idx, t_full:L] = qb_tail

    return aa, d, h, q, valid_mask


def bwdr_to_ric(
    y: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> torch.Tensor:
    """Convert unnormalized 67D BWDR features ``[..., T, 67]`` back to canonical 67D RIC."""
    squeeze_batch = y.ndim == 2
    y_in = y.unsqueeze(0) if squeeze_batch else y
    orig_shape = y_in.shape
    B_flat = int(torch.tensor(orig_shape[:-2]).prod().item()) if len(orig_shape) > 2 else 1
    T = orig_shape[-2]

    aa, d, h, q, valid_mask = _bwdr_decode_components(y_in, lengths=lengths, block_size=block_size)
    y_flat = y_in.reshape(B_flat, T, POSE_DIM)

    ric_xz = rotate_yaw(d, -aa[..., 1:])[..., [0, 2]]
    ric_local = rotate_yaw(q, -aa[..., :-1].unsqueeze(-1)).reshape(B_flat, T, JOINTS_NON_ROOT * 3)
    x = torch.cat((y_flat[..., :1], ric_xz, h.unsqueeze(-1), ric_local), dim=-1)
    if valid_mask is not None:
        x = x * valid_mask.unsqueeze(-1).to(x.dtype)
    x = x.reshape(orig_shape)
    return x.squeeze(0) if squeeze_batch else x


def bwdr_to_world_joints(
    y: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> torch.Tensor:
    """Recover 22 world-space joints ``[..., T, 22, 3]`` directly from unnormalized BWDR."""
    squeeze_batch = y.ndim == 2
    y_in = y.unsqueeze(0) if squeeze_batch else y
    orig_shape = y_in.shape
    T = orig_shape[-2]

    _, d, h, q, valid_mask = _bwdr_decode_components(y_in, lengths=lengths, block_size=block_size)
    B_flat = d.shape[0]
    root_xz = torch.cumsum(
        torch.cat((d.new_zeros((B_flat, 1, 3)), d[:, :-1, :]), dim=1),
        dim=1,
    )
    root = torch.stack((root_xz[..., 0], h, root_xz[..., 2]), dim=-1)
    p = q.clone()
    p[..., 0] = p[..., 0] + root[..., 0:1]
    p[..., 2] = p[..., 2] + root[..., 2:3]
    world = torch.cat((root.unsqueeze(-2), p), dim=-2)
    if valid_mask is not None:
        world = world * valid_mask.unsqueeze(-1).unsqueeze(-1).to(world.dtype)
    world = world.reshape(orig_shape[:-1] + (JOINTS_NON_ROOT + 1, 3))
    return world.squeeze(0) if squeeze_batch else world


class BWDRNormalizer(nn.Module):
    """Phase-specific or standard Z-normalization for 67D BWDR features.

    When ``phase_specific=True``, displacement rows (``t % block_size != block_size - 1``,
    plus non-terminal frames of incomplete blocks) and anchor rows (the final frame of each
    block) use separate ``(mean, std)`` statistics for channels ``3:67`` while channels ``0:3``
    can also be phase-normalized or shared depending on the fitted ``[2, 67]`` buffers.
    """

    def __init__(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        block_size: int = DEFAULT_BLOCK_SIZE,
        phase_specific: bool = True,
    ):
        super().__init__()
        mean_t = torch.as_tensor(mean, dtype=torch.float32)
        std_t = torch.as_tensor(std, dtype=torch.float32)
        if phase_specific:
            if mean_t.shape != (2, POSE_DIM) or std_t.shape != (2, POSE_DIM):
                raise ValueError(f"Expected shape (2, {POSE_DIM}) for phase-specific stats")
        else:
            if mean_t.shape != (POSE_DIM,) or std_t.shape != (POSE_DIM,):
                raise ValueError(f"Expected shape ({POSE_DIM},) for global stats")
        self.register_buffer("mean", mean_t)
        self.register_buffer("std", std_t.clamp(min=1e-6))
        self.block_size = block_size
        self.phase_specific = phase_specific

    def _anchor_mask(
        self, T: int, device: torch.device, lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Boolean mask [1, T] or [B, T] indicating which frames hold anchor rows."""
        idx = torch.arange(T, device=device)
        if lengths is None:
            is_anchor = ((idx + 1) % self.block_size == 0) | (idx == T - 1)
            return is_anchor.unsqueeze(0)
        l_t = lengths.unsqueeze(1)
        is_anchor = (((idx.unsqueeze(0) + 1) % self.block_size == 0) | (idx.unsqueeze(0) == l_t - 1)) & (
            idx.unsqueeze(0) < l_t
        )
        return is_anchor

    def normalize(self, y: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.phase_specific:
            return (y - self.mean) / self.std
        squeeze_batch = y.ndim == 2
        y_in = y.unsqueeze(0) if squeeze_batch else y
        T = y_in.shape[-2]
        is_anchor = self._anchor_mask(T, y_in.device, lengths=lengths).unsqueeze(-1)
        mean = torch.where(is_anchor, self.mean[1], self.mean[0])
        std = torch.where(is_anchor, self.std[1], self.std[0])
        out = (y_in - mean) / std
        if lengths is not None:
            valid = (torch.arange(T, device=y_in.device).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(-1)
            out = out * valid.to(out.dtype)
        return out.squeeze(0) if squeeze_batch else out

    def denormalize(self, y_norm: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.phase_specific:
            return y_norm * self.std + self.mean
        squeeze_batch = y_norm.ndim == 2
        y_in = y_norm.unsqueeze(0) if squeeze_batch else y_norm
        T = y_in.shape[-2]
        is_anchor = self._anchor_mask(T, y_in.device, lengths=lengths).unsqueeze(-1)
        mean = torch.where(is_anchor, self.mean[1], self.mean[0])
        std = torch.where(is_anchor, self.std[1], self.std[0])
        out = y_in * std + mean
        if lengths is not None:
            valid = (torch.arange(T, device=y_in.device).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(-1)
            out = out * valid.to(out.dtype)
        return out.squeeze(0) if squeeze_batch else out
