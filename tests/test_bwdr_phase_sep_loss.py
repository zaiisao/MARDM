"""Focused unit tests for phase-separated BWDR losses, boundary indexing, and masking."""

import numpy as np
import torch

from utils.bwdr import BWDRNormalizer, ric_to_bwdr
from utils.bwdr_losses import compute_bwdr_phase_separated_loss


def _make_norm():
    return BWDRNormalizer(
        torch.zeros((2, 67), dtype=torch.float32),
        torch.ones((2, 67), dtype=torch.float32) * 0.25,
        block_size=4,
        phase_specific=True,
    )


def _make_motion(B=2, T=16, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.2, (B, T, 67)).astype(np.float32)
    x[..., 0] *= 0.3
    x[..., 1:3] *= 0.2
    x[..., 3] += 1.0
    return torch.from_numpy(x)


def test_phase_separation_anchor_only_affects_boundary():
    norm = _make_norm()
    tgt = norm.normalize(ric_to_bwdr(_make_motion(B=1, T=16)))
    pred = tgt.clone()
    # Perturb block-0 anchor (t=3, non-root channels): shifts frames 0..3 equally,
    # so interior edges 0->1, 1->2, 2->3 are unchanged while boundary edge 3->4 changes.
    pred[0, 3, 4:7] += 0.3
    _, comp = compute_bwdr_phase_separated_loss(pred, tgt, norm, w_position=0.5, w_interior=0.4, w_boundary=0.015)
    assert comp["interior"].item() < 1e-10
    assert comp["boundary"].item() > 1e-2


def test_valid_length_masking_and_padding_isolation():
    norm = _make_norm()
    lengths = torch.tensor([11, 16], dtype=torch.long)
    x = _make_motion(B=2, T=20)
    tgt_clean = norm.normalize(ric_to_bwdr(x, lengths=lengths), lengths=lengths)
    pred_clean = (tgt_clean + 0.05 * torch.randn_like(tgt_clean)).detach().requires_grad_(True)

    tgt_dirty = tgt_clean.clone()
    tgt_dirty[0, 11:] = 88.0
    pred_dirty = pred_clean.detach().clone()
    pred_dirty[0, 11:] = -55.0
    pred_dirty.requires_grad_(True)

    l_c, c_c = compute_bwdr_phase_separated_loss(pred_clean, tgt_clean, norm, lengths=lengths)
    l_d, c_d = compute_bwdr_phase_separated_loss(pred_dirty, tgt_dirty, norm, lengths=lengths)
    for k in c_c:
        assert abs(c_c[k].item() - c_d[k].item()) < 1e-6, k
    assert abs(l_c.item() - l_d.item()) < 1e-6

    g_c = torch.autograd.grad(l_c, pred_clean)[0]
    g_d = torch.autograd.grad(l_d, pred_dirty)[0]
    assert torch.max(torch.abs(g_c[0, :11] - g_d[0, :11])).item() < 1e-6
    assert torch.max(torch.abs(g_d[0, 11:])).item() == 0.0


def test_finite_difference_gradient_parity():
    norm = BWDRNormalizer(
        torch.zeros((2, 67), dtype=torch.float64),
        torch.ones((2, 67), dtype=torch.float64) * 0.25,
        block_size=4,
        phase_specific=True,
    )
    x = _make_motion(B=1, T=12).double()
    tgt = norm.normalize(ric_to_bwdr(x))
    pred = (tgt + 0.03 * torch.randn_like(tgt)).detach().requires_grad_(True)
    loss, comp = compute_bwdr_phase_separated_loss(pred, tgt, norm, w_position=0.5, w_interior=0.4, w_boundary=0.015)
    g_auto = torch.autograd.grad(loss, pred)[0]
    assert torch.isfinite(g_auto).all()

    eps = 1e-6
    for t_idx, ch_idx in [(1, 4), (3, 4), (5, 1)]:
        p_plus = pred.detach().clone()
        p_minus = pred.detach().clone()
        p_plus[0, t_idx, ch_idx] += eps
        p_minus[0, t_idx, ch_idx] -= eps
        lp, _ = compute_bwdr_phase_separated_loss(p_plus, tgt, norm, w_position=0.5, w_interior=0.4, w_boundary=0.015)
        lm, _ = compute_bwdr_phase_separated_loss(p_minus, tgt, norm, w_position=0.5, w_interior=0.4, w_boundary=0.015)
        fd = (lp.item() - lm.item()) / (2 * eps)
        assert abs(fd - g_auto[0, t_idx, ch_idx].item()) < 1e-5
