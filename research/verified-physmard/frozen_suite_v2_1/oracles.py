"""Independent small mathematical anchors; deliberately imports no target code."""
import itertools
import math

import torch


def transition_table():
    states = range(7)
    stick_states = {1, 3, 5}
    regions = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2}
    out = []
    for prev in states:
        row = []
        for cur in states:
            if prev == cur and cur in stick_states:
                row.append(1)
            elif prev in regions and cur in regions and regions[prev] == regions[cur]:
                row.append(2)
            else:
                row.append(0)
        out.append(row)
    return out


def enumerate_logz(log_init, log_node, log_edge):
    """Tiny chain oracle by explicit path enumeration, not forward recursion."""
    states, frames = log_node.shape
    scores = []
    for path in itertools.product(range(states), repeat=frames):
        value = log_init[path[0]] + log_node[path[0], 0]
        for t in range(1, frames):
            value = value + log_edge[t - 1, path[t - 1], path[t]] + log_node[path[t], t]
        scores.append(value)
    return torch.logsumexp(torch.stack(scores), dim=0)


def gaussian_kl(mu_q, chol_q, mu_p, chol_p):
    cov_q, cov_p = chol_q @ chol_q.T, chol_p @ chol_p.T
    delta, k = mu_p - mu_q, mu_q.numel()
    return 0.5 * (
        torch.trace(torch.linalg.solve(cov_p, cov_q))
        + delta @ torch.linalg.solve(cov_p, delta) - k
        + torch.linalg.slogdet(cov_p).logabsdet
        - torch.linalg.slogdet(cov_q).logabsdet
    )


def gaussian_nll(residual, sigma):
    return 0.5 * (residual / sigma) ** 2 + math.log(sigma) + 0.5 * math.log(2 * math.pi)
