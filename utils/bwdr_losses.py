"""Gradient-calibrated position-velocity reconstruction objective for BWDR AE."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from utils.bwdr import BWDRNormalizer, DEFAULT_BLOCK_SIZE, bwdr_to_world_joints

POS_SCALE = 0.151263659
DISP_SCALE = 0.021623733
W_POSITION = 0.2732215
W_DISPLACEMENT = 0.009281855


def _masked_smooth_l1(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return F.smooth_l1_loss(pred, target)
    loss_el = F.smooth_l1_loss(pred, target, reduction="none")
    m = mask.to(loss_el.dtype)
    while m.ndim < loss_el.ndim:
        m = m.unsqueeze(-1)
    denom = (m.sum() * (loss_el.numel() // mask.numel())).clamp(min=1.0)
    return (loss_el * m).sum() / denom


def _horizontal_root_relative_positions(world: torch.Tensor) -> torch.Tensor:
    """Subtract horizontal root (x, z) at each frame for all 22 joints, preserving vertical y."""
    rel = world.clone()
    rel[..., 0] = rel[..., 0] - world[..., :1, 0]
    rel[..., 2] = rel[..., 2] - world[..., :1, 2]
    return rel


def compute_bwdr_posvel_loss(
    pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    bwdr_norm: BWDRNormalizer,
    lengths: Optional[torch.Tensor] = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
    use_posvel: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute BWDR AE reconstruction loss with optional gradient-calibrated position-velocity terms.

    Returns:
        total_loss: scalar tensor with gradients.
        components: dict containing ``native``, ``native_rec``, ``native_exp``,
            ``position``, ``displacement``, and ``total``.
    """
    B, T, C = pred_norm.shape
    frame_mask = None
    edge_mask = None
    if lengths is not None:
        l_t = torch.as_tensor(lengths, device=pred_norm.device, dtype=torch.long)
        idx = torch.arange(T, device=pred_norm.device).unsqueeze(0)
        frame_mask = idx < l_t.unsqueeze(1)  # [B, T]
        edge_mask = idx[:, 1:] < l_t.unsqueeze(1)  # [B, T-1]

    loss_rec = _masked_smooth_l1(pred_norm, target_norm, frame_mask)
    loss_exp = _masked_smooth_l1(pred_norm[..., 4:67], target_norm[..., 4:67], frame_mask)
    loss_native = loss_rec + loss_exp

    if not use_posvel:
        zero = loss_native.new_zeros(())
        return loss_native, {
            "native_rec": loss_rec,
            "native_exp": loss_exp,
            "native": loss_native,
            "position": zero,
            "displacement": zero,
            "total": loss_native,
        }

    pred_raw = bwdr_norm.denormalize(pred_norm, lengths=lengths)
    target_raw = bwdr_norm.denormalize(target_norm, lengths=lengths)

    world_pred = bwdr_to_world_joints(pred_raw, lengths=lengths, block_size=block_size)
    world_target = bwdr_to_world_joints(target_raw, lengths=lengths, block_size=block_size)

    pos_pred = _horizontal_root_relative_positions(world_pred)
    pos_target = _horizontal_root_relative_positions(world_target)
    pos_sq = (pos_pred - pos_target).square()
    if frame_mask is not None:
        fm = frame_mask[:, :, None, None].to(pos_sq.dtype)
        pos_mse = (pos_sq * fm).sum() / (fm.sum() * 22.0 * 3.0).clamp(min=1.0)
    else:
        pos_mse = pos_sq.mean()
    loss_position = pos_mse / (POS_SCALE ** 2)

    disp_pred = world_pred[:, 1:] - world_pred[:, :-1]
    disp_target = world_target[:, 1:] - world_target[:, :-1]
    disp_sq = (disp_pred - disp_target).square()
    if edge_mask is not None:
        em = edge_mask[:, :, None, None].to(disp_sq.dtype)
        disp_mse = (disp_sq * em).sum() / (em.sum() * 22.0 * 3.0).clamp(min=1.0)
    else:
        disp_mse = disp_sq.mean()
    loss_displacement = disp_mse / (DISP_SCALE ** 2)

    loss_total = loss_native + W_POSITION * loss_position + W_DISPLACEMENT * loss_displacement
    return loss_total, {
        "native_rec": loss_rec,
        "native_exp": loss_exp,
        "native": loss_native,
        "position": loss_position,
        "displacement": loss_displacement,
        "total": loss_total,
    }


def compute_bwdr_phase_separated_loss(
    pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    bwdr_norm: BWDRNormalizer,
    w_position: float = 0.5,
    w_interior: float = 0.4,
    w_boundary: float = 0.015,
    lengths: Optional[torch.Tensor] = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute phase-separated BWDR AE reconstruction loss with independent interior/boundary terms."""
    B, T, _ = pred_norm.shape
    frame_mask = None
    edge_mask = None
    if lengths is not None:
        l_t = torch.as_tensor(lengths, device=pred_norm.device, dtype=torch.long)
        idx = torch.arange(T, device=pred_norm.device).unsqueeze(0)
        frame_mask = idx < l_t.unsqueeze(1)
        edge_mask = idx[:, 1:] < l_t.unsqueeze(1)

    loss_rec = _masked_smooth_l1(pred_norm, target_norm, frame_mask)
    loss_exp = _masked_smooth_l1(pred_norm[..., 4:67], target_norm[..., 4:67], frame_mask)
    loss_native = loss_rec + loss_exp

    pred_raw = bwdr_norm.denormalize(pred_norm, lengths=lengths)
    target_raw = bwdr_norm.denormalize(target_norm, lengths=lengths)
    world_pred = bwdr_to_world_joints(pred_raw, lengths=lengths, block_size=block_size)
    world_target = bwdr_to_world_joints(target_raw, lengths=lengths, block_size=block_size)

    pos_sq = (
        _horizontal_root_relative_positions(world_pred)
        - _horizontal_root_relative_positions(world_target)
    ).square()
    if frame_mask is not None:
        fm = frame_mask[:, :, None, None].to(pos_sq.dtype)
        pos_mse = (pos_sq * fm).sum() / (fm.sum() * 22.0 * 3.0).clamp(min=1.0)
    else:
        pos_mse = pos_sq.mean()
    loss_position = pos_mse / (POS_SCALE ** 2)

    disp_sq = ((world_pred[:, 1:] - world_pred[:, :-1]) - (world_target[:, 1:] - world_target[:, :-1])).square()
    is_bnd = ((torch.arange(T - 1, device=pred_norm.device) + 1) % block_size) == 0  # [T-1]
    is_int = ~is_bnd

    if edge_mask is not None:
        int_m = (edge_mask & is_int.unsqueeze(0))[:, :, None, None].to(disp_sq.dtype)
        bnd_m = (edge_mask & is_bnd.unsqueeze(0))[:, :, None, None].to(disp_sq.dtype)
        int_mse = (disp_sq * int_m).sum() / (int_m.sum() * 22.0 * 3.0).clamp(min=1.0)
        bnd_mse = (disp_sq * bnd_m).sum() / (bnd_m.sum() * 22.0 * 3.0).clamp(min=1.0)
    else:
        int_mse = disp_sq[:, is_int].mean()
        bnd_mse = disp_sq[:, is_bnd].mean()

    loss_interior = int_mse / (DISP_SCALE ** 2)
    loss_boundary = bnd_mse / (DISP_SCALE ** 2)
    loss_total = (
        loss_native
        + w_position * loss_position
        + w_interior * loss_interior
        + w_boundary * loss_boundary
    )
    return loss_total, {
        "native_rec": loss_rec,
        "native_exp": loss_exp,
        "native": loss_native,
        "position": loss_position,
        "interior": loss_interior,
        "boundary": loss_boundary,
        "total": loss_total,
    }
