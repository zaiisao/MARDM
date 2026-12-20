"""Exact partially supervised negative log-likelihood for the 7-state contact Markov chain.

Implements:
    L_sup = log Z - log Z_C
using the canonical differentiable `chain_log_partition_forward` from `models.foot_contact.chain`.
Incompatible states are masked to -inf in the unary frame potential while preserving ALL
transition-dependent velocity factors. Never backpropagates through sampled FFBS paths.
"""

import torch
from models.foot_contact.chain import chain_log_partition_forward


def partial_supervised_nll(init_lp, f_ll, edge_lp, compat_mask, lengths, reduction="per_frame"):
    """Compute exact L_sup = log Z - log Z_C.

    Args:
        init_lp: [B, 7] log prior initial state distribution
        f_ll: [B, T, 7] unary observation log-potentials
        edge_lp: [B, T-1, 7, 7] combined log-transition + edge velocity potentials
        compat_mask: [B, T, 7] bool mask (True = state compatible with annotation at frame t)
        lengths: [B] valid sequence lengths
        reduction: "per_frame" (total / total_valid_frames), "per_seq" (mean over B), or "none" ([B])
    Returns:
        loss scalar (or [B] tensor), plus dict of diagnostics (log_z, log_z_c).
    """
    B, T, K = f_ll.shape
    device = f_ll.device
    lengths = torch.as_tensor(lengths, device=device, dtype=torch.long)
    valid_t = torch.arange(T, device=device)[None] < lengths[:, None]  # [B, T]

    # Validate: every valid frame must have at least one compatible state.
    # For padded frames, allow all states so they never create -inf.
    safe_mask = torch.where(valid_t.unsqueeze(-1), compat_mask.bool(), torch.ones_like(compat_mask, dtype=torch.bool))
    has_any = safe_mask.any(dim=-1)  # [B, T]
    if not has_any.all():
        bad = (~has_any).nonzero(as_tuple=False)[:5].tolist()
        raise ValueError(f"Impossible/contradictory annotation mask at (batch, frame) indices: {bad}")

    # Exact unconstrained log Z
    log_z = chain_log_partition_forward(init_lp, f_ll, edge_lp, lengths)

    # Exact constrained log Z_C via finite large-negative unary mask:
    # exp(-1e4) == 0 in float32 and exp(-1e9) == 0 in float64, while avoiding logsumexp backward NaNs
    # caused by literal -inf inside torch.where.
    penalty = -1e9 if f_ll.dtype == torch.float64 else -1e4
    mask_val = torch.full_like(f_ll, penalty)
    f_ll_masked = torch.where(safe_mask, f_ll, mask_val)
    log_z_c = chain_log_partition_forward(init_lp, f_ll_masked, edge_lp, lengths)

    nll_seq = (log_z - log_z_c).clamp_min(0.0)
    if reduction == "none":
        loss = nll_seq
    elif reduction == "per_seq":
        loss = nll_seq.mean()
    elif reduction == "per_frame":
        loss = nll_seq.sum() / lengths.to(f_ll.dtype).sum().clamp_min(1.0)
    else:
        raise ValueError(f"Unknown reduction: {reduction}")
    return loss, {"log_z": log_z.detach(), "log_z_c": log_z_c.detach()}
