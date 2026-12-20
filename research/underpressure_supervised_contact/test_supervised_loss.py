"""Deterministic brute-force tests verifying exact constrained partition function & gradients."""
import itertools
import pytest
import torch

from research.underpressure_supervised_contact.supervised_loss import partial_supervised_nll


def _brute_log_z(init_lp, f_ll, edge_lp, mask=None):
    T, K = f_ll.shape
    terms = []
    for path in itertools.product(range(K), repeat=T):
        if mask is not None and not all(mask[t, path[t]] for t in range(T)):
            continue
        val = init_lp[path[0]] + f_ll[0, path[0]]
        for t in range(1, T):
            val = val + edge_lp[t - 1, path[t - 1], path[t]] + f_ll[t, path[t]]
        terms.append(val)
    return torch.logsumexp(torch.stack(terms), dim=0)


def test_unconstrained_mask_gives_zero_loss():
    torch.manual_seed(0)
    B, T, K = 2, 5, 7
    lengths = torch.tensor([5, 3])
    init_lp = torch.log_softmax(torch.randn(B, K), dim=-1)
    f_ll = torch.randn(B, T, K, requires_grad=True)
    edge_lp = torch.randn(B, T - 1, K, K)
    mask = torch.ones(B, T, K, dtype=torch.bool)
    loss, _ = partial_supervised_nll(init_lp, f_ll, edge_lp, mask, lengths)
    assert abs(loss.item()) < 1e-6


def test_partial_and_full_mask_match_brute_force_and_gradients():
    torch.manual_seed(1)
    T, K = 4, 3  # 3^4 = 81 paths
    lengths = torch.tensor([T])
    init_lp = torch.log_softmax(torch.randn(1, K, dtype=torch.float64), dim=-1)
    f_ll = torch.randn(1, T, K, dtype=torch.float64, requires_grad=True)
    edge_lp = torch.randn(1, T - 1, K, K, dtype=torch.float64, requires_grad=True)

    # Partial mask: frame 0 allows {0,1}, frame 1 allows {1,2}, frame 2 allows all, frame 3 allows {0}
    mask = torch.tensor([[[True, True, False],
                          [False, True, True],
                          [True, True, True],
                          [True, False, False]]])
    loss, _ = partial_supervised_nll(init_lp, f_ll, edge_lp, mask, lengths, reduction="none")
    ref = _brute_log_z(init_lp[0], f_ll[0], edge_lp[0]) - _brute_log_z(init_lp[0], f_ll[0], edge_lp[0], mask[0])
    assert abs(loss[0].item() - ref.item()) < 1e-12

    g_f, g_e = torch.autograd.grad(loss[0], [f_ll, edge_lp], retain_graph=True)
    r_f, r_e = torch.autograd.grad(ref, [f_ll, edge_lp])
    assert (g_f - r_f).abs().max().item() < 1e-12
    assert (g_e - r_e).abs().max().item() < 1e-12

    # Fully specified single path
    full_mask = torch.zeros(1, T, K, dtype=torch.bool)
    for t, st in enumerate((0, 2, 1, 2)):
        full_mask[0, t, st] = True
    loss_full, _ = partial_supervised_nll(init_lp, f_ll, edge_lp, full_mask, lengths, reduction="none")
    ref_full = _brute_log_z(init_lp[0], f_ll[0], edge_lp[0]) - _brute_log_z(init_lp[0], f_ll[0], edge_lp[0], full_mask[0])
    assert abs(loss_full[0].item() - ref_full.item()) < 1e-12


def test_impossible_mask_raises():
    B, T, K = 1, 3, 7
    mask = torch.ones(B, T, K, dtype=torch.bool)
    mask[0, 1, :] = False  # contradictory at valid frame 1
    with pytest.raises(ValueError, match="Impossible/contradictory"):
        partial_supervised_nll(
            torch.log_softmax(torch.zeros(B, K), dim=-1),
            torch.zeros(B, T, K),
            torch.zeros(B, T - 1, K, K),
            mask,
            torch.tensor([3]),
        )


def test_frozen_velocity_params_unchanged():
    from models.foot_contact.likelihood import PhysicalObservationLikelihood
    lik = PhysicalObservationLikelihood()
    vel_names = ("raw_stick_sd", "raw_slide_increment", "raw_free_increment")
    for n, p in lik.named_parameters():
        p.requires_grad_(n not in vel_names)
    init_vel = {n: p.detach().clone() for n, p in lik.named_parameters() if n in vel_names}
    opt = torch.optim.SGD([p for p in lik.parameters() if p.requires_grad], lr=1e-2)

    B, T = 2, 12
    ank = torch.tensor([[[0.0, 0.08, 0.0]]]).expand(B, T, 3).clone()
    toe = torch.tensor([[[0.16, 0.05, 0.0]]]).expand(B, T, 3).clone()
    geom = torch.tensor([[0.0, -0.1, 0.8, -0.1, 1.0, -0.1]]).expand(B, 6).clone()
    f_ll, e_ll = lik.compatibility(ank, toe, geom, torch.tensor([T, T]))
    init_lp = torch.log_softmax(torch.zeros(B, 7), dim=-1)
    edge_lp = torch.log_softmax(torch.zeros(B, T - 1, 7, 7), dim=-1) + e_ll
    mask = torch.zeros(B, T, 7, dtype=torch.bool)
    mask[:, :6, 1:3] = True
    mask[:, 6:, 0] = True
    loss, _ = partial_supervised_nll(init_lp, f_ll, edge_lp, mask, torch.tensor([T, T]))
    opt.zero_grad(); loss.backward(); opt.step()
    for n, p in lik.named_parameters():
        if n in vel_names:
            assert torch.equal(p.detach(), init_vel[n])
    assert lik.raw_contact_sd.grad is not None and lik.raw_contact_sd.grad.abs().item() > 0
