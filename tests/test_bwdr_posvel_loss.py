"""Essential correctness checks for BWDR position-velocity reconstruction objective."""

import numpy as np
import torch

from utils.bwdr import BWDRNormalizer, ric_to_bwdr
from utils.bwdr_losses import (
    DISP_SCALE,
    POS_SCALE,
    W_DISPLACEMENT,
    W_POSITION,
    compute_bwdr_posvel_loss,
)


def _make_norm():
    mean = torch.zeros((2, 67), dtype=torch.float32)
    std = torch.ones((2, 67), dtype=torch.float32) * 0.25
    return BWDRNormalizer(mean, std, block_size=4, phase_specific=True)


def _make_motion(B=2, T=16, seed=123):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.2, (B, T, 67)).astype(np.float32)
    x[..., 0] *= 0.3
    x[..., 1:3] *= 0.2
    x[..., 3] += 1.0
    return torch.from_numpy(x)


def test_zero_loss_when_identical():
    norm = _make_norm()
    y = norm.normalize(ric_to_bwdr(_make_motion()))
    loss, comp = compute_bwdr_posvel_loss(y, y.clone(), norm, use_posvel=True)
    for k, v in comp.items():
        assert abs(v.item()) < 1e-12, f"{k} nonzero: {v.item()}"
    assert abs(loss.item()) < 1e-12


def test_detects_isolated_boundary_error_and_gradients():
    norm = _make_norm()
    tgt = norm.normalize(ric_to_bwdr(_make_motion(B=1, T=16)))
    pred = tgt.clone().detach().requires_grad_(True)

    # Perturb block-0 anchor (t=3) slightly -> creates boundary error at edge 3->4
    with torch.no_grad():
        pred_pert = tgt.clone()
        pred_pert[0, 3, 4:7] += 0.2
    pred_pert = pred_pert.detach().requires_grad_(True)

    loss, comp = compute_bwdr_posvel_loss(pred_pert, tgt, norm, use_posvel=True)
    assert comp["displacement"].item() > 0.0
    assert comp["position"].item() > 0.0

    # Check gradients from both physical terms separately (finite, nonzero on root and non-root)
    g_pos = torch.autograd.grad(comp["position"], pred_pert, retain_graph=True)[0]
    g_disp = torch.autograd.grad(comp["displacement"], pred_pert)[0]
    assert torch.isfinite(g_pos).all() and torch.isfinite(g_disp).all()
    assert g_pos.abs().sum().item() > 0.0
    assert g_disp.abs().sum().item() > 0.0
    assert g_disp[0, :, 1:3].abs().sum().item() > 0.0  # root horizontal displacement grad
    assert g_disp[0, :, 4:67].abs().sum().item() > 0.0  # non-root grad


def test_nonzero_velocity_preserved_not_suppressed():
    norm = _make_norm()
    x = _make_motion(B=1, T=16)
    x[..., 1] = 0.05  # strong constant forward root motion
    tgt = norm.normalize(ric_to_bwdr(x))
    pred = tgt.clone().detach().requires_grad_(True)
    loss, _ = compute_bwdr_posvel_loss(pred, tgt, norm, use_posvel=True)
    g = torch.autograd.grad(loss, pred)[0]
    assert torch.max(torch.abs(g)).item() < 1e-7


def test_padding_does_not_affect_losses_or_valid_gradients():
    norm = _make_norm()
    lengths = torch.tensor([12, 16], dtype=torch.long)
    x = _make_motion(B=2, T=20)
    tgt_clean = norm.normalize(ric_to_bwdr(x, lengths=lengths), lengths=lengths)
    pred_clean = (tgt_clean + 0.05 * torch.randn_like(tgt_clean)).detach().requires_grad_(True)

    tgt_dirty = tgt_clean.clone()
    tgt_dirty[0, 12:] = 99.0
    pred_dirty_data = pred_clean.detach().clone()
    pred_dirty_data[0, 12:] = -77.0
    pred_dirty = pred_dirty_data.requires_grad_(True)

    l_clean, c_clean = compute_bwdr_posvel_loss(pred_clean, tgt_clean, norm, lengths=lengths, use_posvel=True)
    l_dirty, c_dirty = compute_bwdr_posvel_loss(pred_dirty, tgt_dirty, norm, lengths=lengths, use_posvel=True)

    for k in c_clean:
        assert abs(c_clean[k].item() - c_dirty[k].item()) < 1e-6, k
    assert abs(l_clean.item() - l_dirty.item()) < 1e-6

    g_clean = torch.autograd.grad(l_clean, pred_clean)[0]
    g_dirty = torch.autograd.grad(l_dirty, pred_dirty)[0]
    assert torch.max(torch.abs(g_clean[0, :12] - g_dirty[0, :12])).item() < 1e-6
    assert torch.max(torch.abs(g_dirty[0, 12:])).item() == 0.0


def test_exact_scaling_constants():
    assert abs(POS_SCALE - 0.151263659) < 1e-12
    assert abs(DISP_SCALE - 0.021623733) < 1e-12
    assert abs(W_POSITION - 0.2732215) < 1e-12
    assert abs(W_DISPLACEMENT - 0.009281855) < 1e-12
