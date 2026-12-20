"""Unit tests verifying posterior-derived oracle reconstruction and KL decomposition."""
import itertools
import torch

from research.fixed_geometry_contact.prior_component_diagnostic.oracle_utils import (
    build_oracle_markov,
    decompose_kl_loss,
    forward_markov_marginals,
)
from models.foot_contact.chain import exact_edge_marginals


def test_oracle_reconstructs_exact_marginals_and_kl_identity():
    torch.manual_seed(0)
    B, T, K = 3, 6, 7
    lengths = torch.tensor([6, 4, 5], dtype=torch.long)
    init_lp = torch.log_softmax(torch.randn(B, K), dim=-1)
    edge_lp = torch.log_softmax(torch.randn(B, T - 1, K, K), dim=-1)
    obs_f = torch.randn(B, T, K)
    obs_e = torch.randn(B, T - 1, K, K)
    gamma, xi = exact_edge_marginals(init_lp, obs_f, edge_lp + obs_e, lengths)

    # Learned fallback is irrelevant for OO when all states have positive mass
    o_init, o_edge, stats = build_oracle_markov(gamma, xi, init_lp, edge_lp, lengths, eps=1e-12)
    nodes_oo, edges_oo = forward_markov_marginals(o_init, o_edge, lengths)

    valid_t = torch.arange(T)[None] < lengths[:, None]
    valid_e = torch.arange(T - 1)[None] < (lengths[:, None] - 1)
    assert (nodes_oo[valid_t] - gamma[valid_t]).abs().max().item() < 1e-5
    assert (edges_oo[valid_e] - xi[valid_e]).abs().max().item() < 1e-5

    _, summary = decompose_kl_loss(gamma, xi, init_lp, edge_lp, lengths)
    assert summary["identity_max_abs_err"] < 1e-12
    assert summary["kl_pi"] >= 0.0 and summary["kl_m_per_trans"] >= 0.0


def test_oracle_exhaustive_path_probabilities_small_chain():
    """Exhaustively enumerate all 3^3 = 27 paths and verify OO reproduces posterior exactly."""
    torch.manual_seed(1)
    T, K = 3, 3
    lengths = torch.tensor([T], dtype=torch.long)
    init_lp = torch.log_softmax(torch.randn(1, K, dtype=torch.float64), dim=-1)
    edge_lp = torch.log_softmax(torch.randn(1, T - 1, K, K, dtype=torch.float64), dim=-1)
    # Build exact joint over 27 paths
    log_p = []
    paths = list(itertools.product(range(K), repeat=T))
    for s0, s1, s2 in paths:
        log_p.append((init_lp[0, s0] + edge_lp[0, 0, s0, s1] + edge_lp[0, 1, s1, s2]).item())
    p_exact = torch.softmax(torch.tensor(log_p, dtype=torch.float64), dim=0)

    gamma = torch.zeros(1, T, K, dtype=torch.float64)
    xi = torch.zeros(1, T - 1, K, K, dtype=torch.float64)
    for prob, (s0, s1, s2) in zip(p_exact, paths):
        gamma[0, 0, s0] += prob
        gamma[0, 1, s1] += prob
        gamma[0, 2, s2] += prob
        xi[0, 0, s0, s1] += prob
        xi[0, 1, s1, s2] += prob

    o_init, o_edge, _ = build_oracle_markov(gamma, xi, init_lp.double(), edge_lp.double(), lengths)
    p_oo = []
    for s0, s1, s2 in paths:
        p_oo.append(torch.exp(o_init[0, s0] + o_edge[0, 0, s0, s1] + o_edge[0, 1, s1, s2]).item())
    max_err = (torch.tensor(p_oo, dtype=torch.float64) - p_exact).abs().max().item()
    assert max_err < 1e-12


def test_oracle_fallback_uses_learned_row_on_zero_mass_state():
    B, T, K = 1, 3, 7
    lengths = torch.tensor([T], dtype=torch.long)
    gamma = torch.zeros(B, T, K)
    gamma[0, :, 0] = 1.0  # states 1..6 have zero posterior mass
    xi = torch.zeros(B, T - 1, K, K)
    xi[0, :, 0, 0] = 1.0
    learned_init = torch.log_softmax(torch.zeros(B, K), dim=-1)
    learned_edge = torch.log_softmax(torch.arange(K, dtype=torch.float32).repeat(B, T - 1, K, 1), dim=-1)

    _, o_edge, stats = build_oracle_markov(gamma, xi, learned_init, learned_edge, lengths, eps=1e-12)
    assert stats["n_fallback_rows"] == 2 * 6
    assert torch.allclose(o_edge[0, 0, 3], learned_edge[0, 0, 3])
    assert abs(torch.exp(o_edge[0, 0, 0, 0]).item() - 1.0) < 1e-6
