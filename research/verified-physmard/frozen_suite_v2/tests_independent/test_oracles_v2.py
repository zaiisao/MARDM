import math

import torch

from oracles import enumerate_logz, gaussian_kl, gaussian_nll, transition_table


def test_transition_oracle_covers_all_49_pairs():
    table = transition_table()
    assert len(table) == 7 and all(len(row) == 7 for row in table)
    assert table[1][1] == table[3][3] == table[5][5] == 1
    assert table[2][2] == table[4][4] == table[6][6] == 2
    assert table[1][2] == table[2][1] == table[3][4] == table[4][3] == table[5][6] == table[6][5] == 2
    assert table[0] == [0] * 7


def test_enumerated_chain_anchor_and_normalized_transition():
    init = torch.log(torch.tensor([.6, .4], dtype=torch.float64))
    node = torch.log(torch.tensor([[1., 3.], [2., 1.]], dtype=torch.float64))
    # Transition probabilities [[.7,.3],[.2,.8]] times edge observations [[1,2],[3,1]].
    edge = torch.log(torch.tensor([[[.7, .6], [.6, .8]]], dtype=torch.float64))
    z = enumerate_logz(init, node, edge)
    assert torch.allclose(z.exp(), torch.tensor(3.70, dtype=torch.float64), atol=1e-12)
    trans = torch.tensor([[.7, .3], [.2, .8]], dtype=torch.float64)
    assert torch.allclose(trans.sum(-1), torch.ones(2, dtype=torch.float64))


def test_dense_correlated_gaussian_kl_oracle():
    qmu = torch.tensor([1., -.5], dtype=torch.float64)
    pmu = torch.tensor([-.2, .3], dtype=torch.float64)
    ql = torch.tensor([[1.2, 0.], [.25, .8]], dtype=torch.float64)
    pl = torch.tensor([[.9, 0.], [-.15, 1.1]], dtype=torch.float64)
    value = gaussian_kl(qmu, ql, pmu, pl)
    assert value > 0 and torch.isfinite(value)
    assert not torch.allclose(gaussian_kl(pmu, pl, qmu, ql), value)


def test_normalized_gaussian_nll_anchors():
    assert math.isclose(gaussian_nll(0., .05), math.log(.05) + .5 * math.log(2 * math.pi))
    assert math.isclose(gaussian_nll(.05, .05) - gaussian_nll(0., .05), .5)
