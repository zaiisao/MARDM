"""Small masked residual adapters for selected DDPM queries on original time grids."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class TemporalAdapter(nn.Module):
    def __init__(self, kind, channels=1792, bottleneck=None, heads=4):
        super().__init__()
        self.kind = kind
        self.disable_temporal = False
        widths = {"A": 33, "B": 31, "C": 32}
        self.width = widths[kind] if bottleneck is None else int(bottleneck)
        self.heads = heads
        if kind == "C" and self.width % heads:
            raise ValueError("attention bottleneck must be divisible by heads")
        r = self.width
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.down = nn.Linear(channels, r)
        if kind == "B":
            self.local = nn.Conv1d(r, r, kernel_size=5, stride=1, padding=2)
        elif kind == "C":
            self.qkv = nn.Linear(r, 3 * r)
            self.attn_out = nn.Linear(r, r)
            self.relative_bias = nn.Parameter(torch.zeros(heads, 5))
        self.up = nn.Linear(r, channels)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x, coordinates=None, sequence_length=None, disable_temporal=False):
        z = F.silu(self.down(self.norm(x)))
        disable_temporal = bool(disable_temporal or self.disable_temporal)
        if self.kind == "A":
            return self.up(z)
        if coordinates is None or sequence_length is None:
            raise ValueError("temporal adapter requires original query coordinates")
        groups, positions = coordinates[:, 0].long(), coordinates[:, 1].long()
        if len(x) == 0:
            return self.up(z)
        if bool((positions < 0).any()) or bool((positions >= sequence_length).any()):
            raise ValueError("temporal query position out of range")
        group_count = int(groups.max().item()) + 1
        grid = z.new_zeros((group_count, sequence_length, self.width))
        valid = torch.zeros((group_count, sequence_length), dtype=torch.bool, device=x.device)
        grid[groups, positions] = z
        valid[groups, positions] = True
        if self.kind == "B":
            conv = self.local
            if disable_temporal:
                z = F.conv1d(grid.transpose(1, 2), conv.weight[:, :, 2:3], conv.bias).transpose(1, 2)
            else:
                z = conv(grid.transpose(1, 2)).transpose(1, 2)
            mixed = F.silu(z)
        else:
            qkv = self.qkv(grid).reshape(
                group_count, sequence_length, 3, self.heads, self.width // self.heads
            )
            q, k, v = qkv.unbind(dim=2)
            indices = torch.arange(sequence_length, device=x.device)
            logits, values, masks = [], [], []
            for slot, delta in enumerate((-2, -1, 0, 1, 2)):
                key_position = indices + delta
                in_bounds = (key_position >= 0) & (key_position < sequence_length)
                safe_position = key_position.clamp(0, sequence_length - 1)
                key_valid = valid[:, safe_position] & in_bounds[None, :]
                if disable_temporal and delta != 0:
                    key_valid = torch.zeros_like(key_valid)
                key = k[:, safe_position]
                value = v[:, safe_position]
                logits.append((q * key).sum(-1) / math.sqrt(self.width // self.heads)
                              + self.relative_bias[:, slot][None, None, :])
                values.append(value)
                masks.append(key_valid)
            scores = torch.stack(logits, dim=-1)
            allowed = torch.stack(masks, dim=-1)[:, :, None, :]
            weights = torch.softmax(scores.masked_fill(~allowed, -1e4), dim=-1)
            value_stack = torch.stack(values, dim=-2)
            mixed = (weights[..., None] * value_stack).sum(dim=-2).reshape(
                group_count, sequence_length, self.width
            )
            mixed = self.attn_out(mixed)
            mixed = mixed * valid[..., None]
        return self.up(mixed[groups, positions])


def make_adapter(kind, channels=1792):
    return TemporalAdapter(kind, channels)
