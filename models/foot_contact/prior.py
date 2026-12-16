"""Text- and geometry-conditioned contact Markov prior."""
import torch
from torch import nn
from torch.nn import functional as F

from .geometry_distributions import _sinusoidal_positions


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
