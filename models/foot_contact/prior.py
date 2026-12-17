"""Text- and geometry-conditioned contact Markov prior."""
import torch
from torch import nn
from torch.nn import functional as F

from .geometry_distributions import _sinusoidal_positions


def weak_path_counts(paths, lengths, num_states=7):
    """Return add-one initial and transition counts from valid weak-state paths."""
    initial = torch.ones(num_states, dtype=torch.float64)
    transition = torch.ones(num_states, num_states, dtype=torch.float64)
    for path, length in zip(paths, lengths):
        valid = torch.as_tensor(path)[:int(length)].to(dtype=torch.long, device="cpu")
        if not len(valid):
            continue
        initial[valid[0]] += 1
        if len(valid) > 1:
            flat = valid[:-1] * num_states + valid[1:]
            transition += torch.bincount(flat, minlength=num_states * num_states).reshape(
                num_states, num_states
            )
    return initial, transition


def weak_path_log_counts(paths, lengths, num_states=7):
    """Add-one normalized initial/transition log probabilities from valid paths."""
    initial, transition = weak_path_counts(paths, lengths, num_states)
    return initial.log().log_softmax(dim=0), transition.log().log_softmax(dim=1)


def marginal_distillation_loss(teacher_node, teacher_edge, student_init,
                               student_edge, lengths):
    """Expected negative log prior under detached teacher node/edge marginals."""
    gamma, xi = teacher_node.detach(), teacher_edge.detach()
    valid_edges = torch.arange(xi.shape[1], device=lengths.device)[None] < (
        lengths[:, None] - 1
    )
    initial_nll = -(gamma[:, 0] * student_init).sum(-1)
    transition_nll = -(xi * student_edge).sum((-1, -2))
    return (initial_nll + (transition_nll * valid_edges).sum(-1)).mean()


class ContactMarkovPrior(nn.Module):
    """Text+geometry time-varying Markov prior of Eq. (127), shared across feet."""
    def __init__(self, text_dim=512, hidden=256, heads=8, layers=4, max_frames=196):
        super().__init__()
        self.geometry_projection = nn.Linear(6, hidden)
        self.text_projection = nn.Linear(text_dim, hidden)
        self.side_embedding = nn.Embedding(2, hidden)
        block = nn.TransformerEncoderLayer(hidden, heads, 1024, batch_first=True,
                                           norm_first=True, activation='gelu', dropout=0.0)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.init_head = nn.Linear(hidden, 7)
        self.edge_head = nn.Linear(hidden, 49)
        self.max_frames = max_frames

    def forward(self, text, geometry, sides, frames):
        h = self.text_projection(text) + self.geometry_projection(geometry) + self.side_embedding(sides)
        h = h[:, None].expand(-1, frames, -1)
        h = self.encoder(h + _sinusoidal_positions(frames, h.shape[-1], h.device, h.dtype)[None])
        init_logits = self.init_head(h[:, 0])
        edge_logits = self.edge_head(h[:, 1:]).view(len(h), frames - 1, 7, 7)
        return F.log_softmax(init_logits, -1), F.log_softmax(edge_logits, -1)
