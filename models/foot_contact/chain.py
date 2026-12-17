"""Log-space inference and exact sampling for finite-state contact chains."""
import torch


def log_matmul(a, b):
    """Matrix product in the log semiring: C[..., i, k] = logsumexp_j (A[..., i, j] + B[..., j, k])."""
    return torch.logsumexp(a[..., :, :, None] + b[..., None, :, :], dim=-2)


def log_prefix_scan(m):
    """Inclusive scan over dim 1 of log-semiring matrices: out[:, t] = m[:, 0] (x) ... (x) m[:, t] (Hillis-Steele)."""
    d = 1
    while d < m.shape[1]:
        m = torch.cat([m[:, :d], log_matmul(m[:, :-d], m[:, d:])], dim=1)
        d *= 2
    return m


def chain_log_partition_forward(init, frame, edge, lengths):
    """Same value as chain_log_partition, by the sequential forward recursion: O(T K^2) instead of O(T log T K^3).

    Used for teacher sampling, where chains are scored one sequence at a time; the parallel scan suits
    batched GPU training. edge is [B, T-1, K, K] or [K, K]; padded steps keep alpha unchanged (identity).
    """
    alpha = init + frame[:, 0]
    for step in range(1, frame.shape[1]):
        step_edge = edge[:, step - 1] if edge.dim() == 4 else edge
        updated = torch.logsumexp(alpha[:, :, None] + step_edge + frame[:, step, None, :], dim=-2)
        alpha = torch.where((step < lengths)[:, None], updated, alpha)
    return torch.logsumexp(alpha, dim=-1)


def chain_log_partition(init, frame, edge, lengths):
    """Compute the exact state-marginalized log score with a parallel prefix scan."""
    t, k = frame.shape[1:]
    if t == 1:
        return torch.logsumexp(init + frame[:, 0], dim=-1)
    eye = torch.full((k, k), -1e9, dtype=frame.dtype, device=frame.device)
    eye.fill_diagonal_(0.0)
    step_valid = (torch.arange(1, t, device=frame.device)[None] < lengths[:, None])[..., None, None]
    transitions = torch.where(step_valid, edge + frame[:, 1:, None, :], eye)

    alpha0 = init + frame[:, 0]
    prefix = log_prefix_scan(transitions)
    final_alpha = torch.logsumexp(
        alpha0[:, :, None] + prefix[:, -1], dim=-2
    )
    return torch.logsumexp(final_alpha, dim=-1)


def chain_marginals(init, frame, edge, lengths):
    """Return exact per-frame state probabilities and the stacked forward log-messages."""
    frames = frame.shape[1]
    alpha = init + frame[:, 0]
    forward = [alpha]
    for t in range(1, frames):
        next_alpha = torch.logsumexp(alpha[:, :, None] + edge[:, t - 1], dim=1) + frame[:, t]
        alpha = torch.where((lengths > t)[:, None], next_alpha, alpha)
        forward.append(alpha)

    beta = torch.zeros_like(forward[-1])
    backward = [beta]
    for t in range(frames - 2, -1, -1):
        previous_beta = torch.logsumexp(
            edge[:, t] + frame[:, t + 1, None, :] + beta[:, None, :], dim=-1
        )
        beta = torch.where((lengths > t + 1)[:, None], previous_beta, torch.zeros_like(beta))
        backward.append(beta)

    backward.reverse()

    forward_messages, backward_messages = torch.stack(forward, dim=1), torch.stack(backward, dim=1)
    marginals = torch.softmax(forward_messages + backward_messages, dim=-1)

    return marginals, forward_messages


def exact_edge_marginals(init, frame, edge, lengths):
    """Forward/backward node and edge marginals for one chain per batch item."""
    gamma, forward = chain_marginals(init, frame, edge, lengths)
    b, t, k = frame.shape
    beta = frame.new_zeros((b, k))
    betas = [None] * t; betas[-1] = beta
    for i in range(t - 2, -1, -1):
        nxt = torch.logsumexp(edge[:, i] + frame[:, i + 1, None, :] + beta[:, None, :], dim=-1)
        beta = torch.where((lengths > i + 1)[:, None], nxt, torch.zeros_like(nxt))
        betas[i] = beta
    z = torch.logsumexp(forward[:, -1], -1)
    xi = []
    for i in range(t - 1):
        log_xi = forward[:, i, :, None] + edge[:, i] + frame[:, i + 1, None, :] + betas[i + 1][:, None, :] - z[:, None, None]
        p = log_xi.exp()
        p = torch.where((lengths > i + 1)[:, None, None], p, torch.zeros_like(p))
        xi.append(p)
    return gamma, torch.stack(xi, 1) if xi else frame.new_zeros((b, 0, k, k))


def ffbs_sample(init, frame, edge, lengths, sample_count, generator=None):
    """Exact forward-filter/backward-sample complete state paths from a chain posterior."""
    gamma, _ = exact_edge_marginals(init, frame, edge, lengths)
    b, t, k = frame.shape
    alpha = [init + frame[:, 0]]
    for i in range(1, t):
        next_alpha = torch.logsumexp(alpha[-1][:, :, None] + edge[:, i - 1], dim=1) + frame[:, i]
        alpha.append(torch.where((lengths > i)[:, None], next_alpha, alpha[-1]))
    alpha = torch.stack(alpha, dim=1)
    paths = torch.zeros(sample_count, b, t, dtype=torch.long, device=frame.device)
    last = (lengths - 1).clamp_min(0)
    for n in range(sample_count):
        for batch in range(b):
            end = int(last[batch])
            paths[n, batch, end] = torch.multinomial(
                gamma[batch, end], 1, generator=generator
            )
            for i in range(end - 1, -1, -1):
                nxt = paths[n, batch, i + 1]
                logits = alpha[batch, i] + edge[batch, i, :, nxt] + frame[batch, i + 1, nxt]
                paths[n, batch, i] = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)
            if end + 1 < t:
                paths[n, batch, end + 1:] = paths[n, batch, end]
    return paths


def path_log_prob(init, edge, frame, edge_ll, path, lengths):
    """Score one state path per batch item, keeping each path paired with its own chain."""
    batch = len(path)
    batch_index = torch.arange(batch, device=path.device)
    score = init.gather(-1, path[:, 0, None]).squeeze(-1) + frame[:, 0].gather(-1, path[:, 0, None]).squeeze(-1)
    for t in range(1, path.shape[1]):
        idx0, idx1 = path[:, t - 1], path[:, t]
        add = (edge[batch_index, t - 1, idx0, idx1]
               + edge_ll[batch_index, t - 1, idx0, idx1]
               + frame[:, t].gather(-1, idx1[:, None]).squeeze(-1))
        score = score + add * (t < lengths)
    return score
