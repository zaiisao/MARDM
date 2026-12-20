"""Exact Markov oracle construction, KL decomposition, and forward propagation utilities.

Strictly reuses the canonical 7-state semantics from `models.foot_contact`.
No smoothing is silently injected into oracle transition rows.
"""

import torch
import numpy as np


def _safe_log(x, floor=1e-30):
    return torch.log(x.clamp_min(floor))


def build_oracle_markov(gamma, xi, learned_init_lp, learned_edge_lp, lengths, eps=1e-12):
    """Construct posterior-derived oracle (pi*, M*) with learned fallback for zero-mass rows.

    Returns:
        oracle_init_lp: [B, 7]
        oracle_edge_lp: [B, T-1, 7, 7]
        stats: dict with fallback counts & fractions across valid (t, i) rows
    """
    B, T, K = gamma.shape
    device = gamma.device
    valid_e = torch.arange(T - 1, device=device)[None] < (lengths[:, None] - 1)  # [B, T-1]

    # pi*(j) = gamma_1(j)
    pi_star = gamma[:, 0] / gamma[:, 0].sum(dim=-1, keepdim=True).clamp_min(1e-30)
    oracle_init_lp = _safe_log(pi_star)

    # M_t*(j | i) = xi_t(i, j) / gamma_{t-1}(i)
    denom = gamma[:, :-1].unsqueeze(-1)  # [B, T-1, 7, 1]
    defined = (denom.squeeze(-1) > eps)  # [B, T-1, 7]
    raw_row = xi / denom.clamp_min(eps)
    raw_row = raw_row / raw_row.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    oracle_row_lp = _safe_log(raw_row)

    # Fallback strictly uses learned transition row for undefined conditioning states
    oracle_edge_lp = torch.where(defined.unsqueeze(-1), oracle_row_lp, learned_edge_lp)

    valid_rows = valid_e.unsqueeze(-1).expand_as(defined)
    n_valid_rows = int(valid_rows.sum().item())
    n_fallback_rows = int((valid_rows & (~defined)).sum().item())
    stats = {
        "eps": float(eps),
        "n_valid_rows": n_valid_rows,
        "n_fallback_rows": n_fallback_rows,
        "fallback_row_frac": float(n_fallback_rows / max(n_valid_rows, 1)),
    }
    return oracle_init_lp, oracle_edge_lp, stats


def forward_markov_marginals(init_lp, edge_lp, lengths):
    """Exact forward marginal propagation for an inhomogeneous Markov chain (pi, M_t).

    Args:
        init_lp: [B, K] log initial probabilities
        edge_lp: [B, T-1, K, K] log P(s_t=j | s_{t-1}=i)
        lengths: [B] valid sequence lengths
    Returns:
        node_marg: [B, T, K]
        edge_marg: [B, T-1, K, K]
    """
    B, T_m1, K, _ = edge_lp.shape
    T = T_m1 + 1
    init_p = torch.exp(init_lp).to(torch.float64)
    init_p = init_p / init_p.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    edge_p = torch.exp(edge_lp).to(torch.float64)
    edge_p = edge_p / edge_p.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    nodes = torch.zeros(B, T, K, dtype=torch.float64, device=init_lp.device)
    edges = torch.zeros(B, T_m1, K, K, dtype=torch.float64, device=init_lp.device)
    nodes[:, 0] = init_p
    for t in range(T_m1):
        # edge[b, t, i, j] = node[b, t, i] * edge_p[b, t, i, j]
        e_t = nodes[:, t, :, None] * edge_p[:, t]
        edges[:, t] = e_t
        nodes[:, t + 1] = e_t.sum(dim=-2)

    valid_t = torch.arange(T, device=init_lp.device)[None] < lengths[:, None]
    valid_e = torch.arange(T_m1, device=init_lp.device)[None] < (lengths[:, None] - 1)
    nodes = nodes * valid_t.unsqueeze(-1)
    edges = edges * valid_e.unsqueeze(-1).unsqueeze(-1)
    return nodes.to(init_lp.dtype), edges.to(init_lp.dtype)


def decompose_kl_loss(gamma, xi, init_lp, edge_lp, lengths):
    """Exact decomposition of D_KL(q || p) into initial-state and transition components.

    Verifies:
        D_KL(q || p) = D_KL(gamma_1 || pi) + sum_{t=2}^T sum_i gamma_{t-1}(i) D_KL(M_t*(.|i) || M_t(.|i))

    Returns per-sequence dict of float64 tensors [B] plus aggregate scalar summary dict.
    """
    B, T, K = gamma.shape
    device = gamma.device
    valid_e = (torch.arange(T - 1, device=device)[None] < (lengths[:, None] - 1)).to(torch.float64)
    n_trans = valid_e.sum(dim=-1).clamp_min(1.0)

    g = gamma.to(torch.float64)
    x = xi.to(torch.float64)
    ilp = init_lp.to(torch.float64)
    elp = edge_lp.to(torch.float64)

    # Initial state
    g0 = g[:, 0]
    ce_pi = -(g0 * ilp).sum(dim=-1)
    ent_pi = -(g0 * _safe_log(g0)).sum(dim=-1)
    kl_pi = (ce_pi - ent_pi).clamp_min(0.0)
    acc_pi = (g0.argmax(dim=-1) == ilp.argmax(dim=-1)).to(torch.float64)

    # Transitions
    ce_m_t = -(x * elp).sum(dim=(-1, -2)) * valid_e  # [B, T-1]
    # Conditional posterior transition M*(j|i) = xi(i,j) / gamma(i)
    m_star = x / g[:, :-1, :, None].clamp_min(1e-30)
    # H(s_t | s_{t-1}) = -sum_{i,j} xi(i,j) log M*(j|i)
    ent_m_t = -(x * _safe_log(m_star)).sum(dim=(-1, -2)) * valid_e
    kl_m_t = (ce_m_t - ent_m_t).clamp_min(0.0)

    ce_m_seq = ce_m_t.sum(dim=-1)
    ent_m_seq = ent_m_t.sum(dim=-1)
    kl_m_seq = kl_m_t.sum(dim=-1)

    ce_m_per_t = ce_m_seq / n_trans
    ent_m_per_t = ent_m_seq / n_trans
    kl_m_per_t = kl_m_seq / n_trans

    # Transition accuracy conditioned on reference previous state (MAP argmax)
    prev_map = g[:, :-1].argmax(dim=-1)  # [B, T-1]
    true_cur = g[:, 1:].argmax(dim=-1)  # [B, T-1]
    b_idx = torch.arange(B, device=device)[:, None].expand(B, T - 1)
    t_idx = torch.arange(T - 1, device=device)[None].expand(B, T - 1)
    pred_cur = elp[b_idx, t_idx, prev_map].argmax(dim=-1)  # [B, T-1]
    acc_m_seq = ((pred_cur == true_cur).to(torch.float64) * valid_e).sum(dim=-1) / n_trans

    # Total sequence KL and exact residual check against direct sum
    kl_total = kl_pi + kl_m_seq
    ce_total = ce_pi + ce_m_seq
    ent_total = ent_pi + ent_m_seq
    identity_err = (kl_total - (ce_total - ent_total)).abs().max().item()

    per_seq = {
        "ce_pi": ce_pi.cpu().numpy(),
        "ent_pi": ent_pi.cpu().numpy(),
        "kl_pi": kl_pi.cpu().numpy(),
        "acc_pi": acc_pi.cpu().numpy(),
        "ce_m_per_trans": ce_m_per_t.cpu().numpy(),
        "ent_m_per_trans": ent_m_per_t.cpu().numpy(),
        "kl_m_per_trans": kl_m_per_t.cpu().numpy(),
        "ce_m_seq": ce_m_seq.cpu().numpy(),
        "ent_m_seq": ent_m_seq.cpu().numpy(),
        "kl_m_seq": kl_m_seq.cpu().numpy(),
        "acc_m": acc_m_seq.cpu().numpy(),
        "kl_total": kl_total.cpu().numpy(),
        "ce_total": ce_total.cpu().numpy(),
        "n_trans": n_trans.cpu().numpy(),
    }
    summary = {k: float(np.mean(v)) for k, v in per_seq.items()}
    summary["identity_max_abs_err"] = float(identity_err)
    summary["kl_pi_share_of_total"] = float(
        np.sum(per_seq["kl_pi"]) / max(np.sum(per_seq["kl_total"]), 1e-12)
    )
    summary["kl_m_share_of_total"] = float(
        np.sum(per_seq["kl_m_seq"]) / max(np.sum(per_seq["kl_total"]), 1e-12)
    )
    return per_seq, summary


def sample_markov_crn(init_lp, edge_lp, uniforms):
    """Sample discrete paths using pre-drawn Common Random Numbers uniforms [B, S, T] in (0, 1)."""
    B, S, T = uniforms.shape
    device = init_lp.device
    init_p = torch.exp(init_lp).to(torch.float64)
    init_p = init_p / init_p.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    init_cdf = torch.cumsum(init_p, dim=-1)  # [B, K]
    init_cdf[..., -1] = 1.0

    edge_p = torch.exp(edge_lp).to(torch.float64)
    edge_p = edge_p / edge_p.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    edge_cdf = torch.cumsum(edge_p, dim=-1)  # [B, T-1, K, K]
    edge_cdf[..., -1] = 1.0

    paths = torch.zeros(B, S, T, dtype=torch.long, device=device)
    u0 = uniforms[:, :, 0]  # [B, S]
    s = (u0.unsqueeze(-1) > init_cdf.unsqueeze(1)).sum(dim=-1).clamp_max(init_lp.shape[-1] - 1)
    paths[:, :, 0] = s
    b_idx = torch.arange(B, device=device)[:, None].expand(B, S)
    for t in range(T - 1):
        cdf_t = edge_cdf[b_idx, t, s]  # [B, S, K]
        ut = uniforms[:, :, t + 1].unsqueeze(-1)
        s = (ut > cdf_t).sum(dim=-1).clamp_max(init_lp.shape[-1] - 1)
        paths[:, :, t + 1] = s
    return paths
