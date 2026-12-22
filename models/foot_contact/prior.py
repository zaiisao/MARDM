"""Text- and geometry-conditioned seven-state contact prior."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _sinusoidal_positions(frames, dimensions, device, dtype):
    positions = torch.arange(frames, device=device, dtype=dtype).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, dimensions, 2, device=device, dtype=dtype)
        * (-math.log(10000.0) / dimensions)
    )
    angles = positions * frequencies
    encoding = torch.zeros(frames, dimensions, device=device, dtype=dtype)
    encoding[:, 0::2] = torch.sin(angles)
    encoding[:, 1::2] = torch.cos(angles[:, : encoding[:, 1::2].shape[1]])
    return encoding


def _factor_log_probs(logits):
    region = F.log_softmax(logits[..., :3], dim=-1)
    zero = torch.zeros_like(logits[..., :1])
    flat = F.log_softmax(torch.cat((zero, logits[..., 3:4]), dim=-1), dim=-1)
    anterior = F.log_softmax(torch.cat((zero, logits[..., 4:7]), dim=-1), dim=-1)
    return torch.cat(
        (
            region[..., :1],
            region[..., 1:2] + flat,
            region[..., 2:3] + anterior,
        ),
        dim=-1,
    )


class ContactPrior(nn.Module):
    """Factorized time-varying prior over the seven contact states."""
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
        initial = _factor_log_probs(self.init_head(h[:, 0]))
        edge_logits = self.edge_head(h[:, 1:]).view(len(h), frames - 1, 7, 7)
        return initial, _factor_log_probs(edge_logits)


def contact_prior_for_lengths(prior, text, geometry, sides, frames, lengths):
    """Evaluate each sequence at its valid length and pad transition scores."""
    lengths = torch.as_tensor(lengths, device=text.device, dtype=torch.long)
    if lengths.shape != (len(text),) or (lengths < 1).any() or (lengths > frames).any():
        raise ValueError("invalid contact lengths")
    if len(text) == 0:
        raise ValueError("empty contact batch")
    if bool((lengths == frames).all()):
        return prior(text, geometry, sides, frames)

    initial = edge = None
    for length in lengths.unique().tolist():
        indices = (lengths == length).nonzero(as_tuple=True)[0]
        group_initial, group_edge = prior(
            text[indices], geometry[indices], sides[indices], length
        )
        if initial is None:
            initial = group_initial.new_empty((len(text), 7))
            edge = group_edge.new_zeros((len(text), frames - 1, 7, 7))
        initial = initial.index_copy(0, indices, group_initial)
        padded_edge = F.pad(group_edge, (0, 0, 0, 0, 0, frames - length))
        edge = edge.index_copy(0, indices, padded_edge)
    return initial, edge
