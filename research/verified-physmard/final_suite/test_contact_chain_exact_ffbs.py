"""Independent enumeration and sampling checks for production chain inference."""
import itertools
import torch

from models.foot_contact.chain import (
    chain_log_partition, chain_log_partition_forward, chain_marginals, ffbs_sample,
)


def _enumerate(init, frame, edge, length):
    states = list(itertools.product(range(init.numel()), repeat=length))
    scores = []
    for path in states:
        score = init[path[0]] + frame[0, path[0]]
        for t in range(1, length):
            score = score + edge[t-1, path[t-1], path[t]] + frame[t, path[t]]
        scores.append(score)
    scores = torch.stack(scores)
    probs = torch.softmax(scores, dim=0)
    z = torch.logsumexp(scores, dim=0)
    nodes = frame.new_zeros((length, init.numel()))
    for p, path in zip(probs, states):
        for t, state in enumerate(path):
            nodes[t, state] += p
    return z, nodes, states, probs


def test_exact_enumeration_variable_lengths_batch_independence_and_ffbs():
    torch.manual_seed(173)
    dtype = torch.float64
    init = torch.tensor([[.2, -.4], [-.3, .6]], dtype=dtype)
    frame = torch.tensor([
        [[.1, -.2], [.3, .0], [-.4, .7]],
        [[-.1, .5], [.2, -.3], [100., -100.]],
    ], dtype=dtype)
    edge = torch.tensor([
        [[[.2, -.5], [.4, .1]], [[-.3, .6], [.8, -.2]]],
        [[[.5, -.1], [-.2, .3]], [[10., -10.], [-10., 10.]]],
    ], dtype=dtype)
    lengths = torch.tensor([3, 2])
    z = chain_log_partition(init, frame, edge, lengths)
    z_forward = chain_log_partition_forward(init, frame, edge, lengths)
    expected = []
    node_expected = []
    path_space = []
    path_probs = []
    for b, length in enumerate(lengths.tolist()):
        zb, nb, paths, probs = _enumerate(init[b], frame[b], edge[b], length)
        expected.append(zb); node_expected.append(nb); path_space.append(paths); path_probs.append(probs)
    expected_z = torch.stack(expected)
    assert torch.allclose(z, expected_z, atol=1e-11, rtol=1e-11)
    assert torch.allclose(z_forward, expected_z, atol=1e-11, rtol=1e-11)
    marginals, _ = chain_marginals(init, frame, edge, lengths)
    for b, length in enumerate(lengths.tolist()):
        assert torch.allclose(marginals[b, :length], node_expected[b], atol=1e-11, rtol=1e-11)
        # A padded suffix repeats the final valid marginal and cannot affect evidence.
        if length < frame.shape[1]:
            assert torch.allclose(marginals[b, length:], marginals[b, length-1:length].expand_as(marginals[b, length:]))

    # Mutating padded potentials must not alter either valid-chain evidence.
    changed_frame, changed_edge = frame.clone(), edge.clone()
    changed_frame[1, 2] = torch.tensor([-1e5, 1e5], dtype=dtype)
    changed_edge[1, 1] = torch.tensor([[1e5, -1e5], [-1e5, 1e5]], dtype=dtype)
    assert torch.allclose(chain_log_partition(init, changed_frame, changed_edge, lengths), expected_z, atol=1e-11)

    # Compare full path frequencies with the independent enumerated posterior.
    draws = ffbs_sample(init, frame, edge, lengths, 30000,
                        generator=torch.Generator().manual_seed(911))
    for b, length in enumerate(lengths.tolist()):
        observed = {}
        for path in draws[:, b, :length].tolist():
            key = tuple(path)
            observed[key] = observed.get(key, 0) + 1
        for path, probability in zip(path_space[b], path_probs[b].tolist()):
            empirical = observed.get(path, 0) / len(draws)
            # 6.5 binomial standard errors plus finite-sample allowance.
            se = (probability * (1 - probability) / len(draws)) ** .5
            assert abs(empirical - probability) <= 6.5 * se + 0.0015

    # Batch changes cannot change exact marginals or evidence of an existing item.
    z_single = chain_log_partition(init[1:2], frame[1:2], edge[1:2], lengths[1:2])
    m_single, _ = chain_marginals(init[1:2], frame[1:2], edge[1:2], lengths[1:2])
    assert torch.allclose(z_single[0], z[1], atol=1e-12)
    assert torch.allclose(m_single[0], marginals[1], atol=1e-12)
