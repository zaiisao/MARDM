"""Geometry and contact tokens used by the validated P0 conditioning model."""
import os
from pathlib import Path

import torch
import torch.nn as nn


class ContactConditioning(nn.Module):
    """Encode two six-value foot geometries and ordered four-frame contact groups."""

    def __init__(self, hidden_dim, state_dim=32, num_states=7, max_motion_tokens=196,
                 geometry_side_dim=16, position_dim=16):
        super().__init__()
        self.num_states = num_states
        self.geometry_side = nn.Embedding(2, geometry_side_dim)
        self.geometry_projection = nn.Linear(6 + geometry_side_dim, hidden_dim)
        self.state_embedding = nn.Embedding(num_states, state_dim)
        self.state_position_side = nn.Embedding(2 * max_motion_tokens, position_dim)
        self.state_projection = nn.Linear(state_dim + position_dim, hidden_dim)
        self.ordered_state_projection = nn.Linear(4 * state_dim, hidden_dim)
        nn.init.zeros_(self.ordered_state_projection.weight)
        nn.init.zeros_(self.ordered_state_projection.bias)

    def geometry_tokens(self, geometry):
        """Encode geometry independently of the contact sequence."""
        if geometry.ndim != 2 or geometry.shape[1] != 12:
            raise ValueError("geometry must have shape [B, 12]")
        batch = geometry.shape[0]
        geometry = geometry.reshape(batch, 2, 6)
        sides = torch.arange(2, device=geometry.device)
        return self.geometry_projection(torch.cat((
            geometry, self.geometry_side(sides)[None].expand(batch, -1, -1)
        ), dim=-1))

    def forward(self, geometry, states, token_count, valid_token_mask):
        batch = states.shape[0]
        frames = 4 * token_count
        if states.dtype != torch.long or states.shape != (batch, 2, frames):
            raise ValueError("contact states must be int64 [B, 2, 4 * token_count]")
        if geometry.shape != (batch, 12):
            raise ValueError("geometry must have shape [B, 12]")

        geometry_tokens = self.geometry_tokens(geometry)

        embedded = self.state_embedding(states)
        phase_features = embedded.reshape(batch, 2, token_count, 4, -1)
        pooled = phase_features.mean(3)
        state_tokens = pooled.permute(0, 2, 1, 3).reshape(batch, 2 * token_count, -1)
        ordered = (phase_features - pooled.unsqueeze(3)).permute(0, 2, 1, 3, 4)
        ordered = ordered.reshape(batch, 2 * token_count, 4 * embedded.shape[-1])
        positions = torch.arange(2 * token_count, device=states.device)
        position_side = self.state_position_side(positions)[None].expand(batch, -1, -1)
        contact_tokens = (
            self.state_projection(torch.cat((state_tokens, position_side), dim=-1))
            + self.ordered_state_projection(ordered)
        )
        valid_side_tokens = valid_token_mask.repeat_interleave(2, dim=1)
        return geometry_tokens, contact_tokens, ~valid_side_tokens


class ContactCrossAttention(nn.Module):
    """Pre-normalized cross-attention residual, initialized as an identity."""

    def __init__(self, hidden_size, num_heads, aligned_local=False):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.attention = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=0.0, batch_first=True
        )
        self.output = nn.Linear(hidden_size, hidden_size)
        self.aligned_local = aligned_local
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, query, keys, key_padding_mask=None):
        normalized = self.norm(query)
        attention_mask = None
        if self.aligned_local:
            batch, query_len = query.shape[:2]
            key_len = keys.shape[1]
            if key_len != 2 * query_len:
                raise ValueError("aligned contact attention expects two ordered keys per motion token")
            query_positions = torch.arange(query_len, device=query.device)[:, None]
            key_positions = torch.arange(key_len, device=query.device)[None, :] // 2
            allowed = (query_positions - key_positions).abs() <= 1
            if key_padding_mask is None:
                per_batch = allowed[None].expand(batch, -1, -1).clone()
            else:
                valid_lengths = (~key_padding_mask).sum(1) // 2
                per_batch = allowed[None].expand(batch, -1, -1).clone()
                for index, valid_length in enumerate(valid_lengths.tolist()):
                    if valid_length < 1:
                        raise ValueError("each sequence needs one valid contact token")
                    per_batch[index, valid_length:, :2] = True
            attention_mask = (~per_batch).repeat_interleave(self.attention.num_heads, dim=0)
        attended = self.attention(
            normalized, keys, keys, key_padding_mask=key_padding_mask,
            attn_mask=attention_mask, need_weights=False,
        )[0]
        return query + self.output(attended)


def load_contact_conditioning_checkpoint(model, checkpoint, variant="ema"):
    """Load a P0 trained delta over an initialized compatible MARDM checkpoint."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False) if isinstance(
        checkpoint, (str, bytes, os.PathLike, Path)
    ) else checkpoint
    key = {"raw": "raw_contact", "ema": "ema_contact"}.get(variant)
    if key is None:
        raise ValueError("variant must be 'raw' or 'ema'")
    if key in saved:
        state = saved[key]
        recorded_names = saved.get("metadata", {}).get("trainable_names")
        if recorded_names is not None and set(state) != set(recorded_names):
            raise RuntimeError("P0 checkpoint delta keys differ from its recorded trainable parameter list")
    else:
        state = saved.get("mardm", saved.get("state_dict", saved))
    current = model.state_dict()
    unexpected = sorted(set(state) - set(current))
    mismatched = sorted(name for name in state.keys() & current.keys()
                        if state[name].shape != current[name].shape)
    if unexpected or mismatched:
        raise RuntimeError(f"P0 checkpoint mismatch: unexpected={unexpected}, shapes={mismatched}")
    if not state:
        raise ValueError("P0 checkpoint contains no model parameters")
    missing = model.load_state_dict(state, strict=False).missing_keys
    return {"loaded_keys": tuple(sorted(state)), "missing_keys": tuple(missing), "variant": variant}

def ordered_contact_features(states, valid):
    """Ordered [batch, token, foot, frame, state] features, zero on padding."""
    b, l = valid.shape
    if states.shape != (b, 2, 4*l):
        raise ValueError("states must have shape [B,2,4*L]")
    features = torch.nn.functional.one_hot(states.long(), 7)
    features = features.reshape(b, 2, l, 4, 7).permute(0, 2, 1, 3, 4)
    return features.reshape(b, l, 56).float().masked_fill(~valid[..., None], 0)
