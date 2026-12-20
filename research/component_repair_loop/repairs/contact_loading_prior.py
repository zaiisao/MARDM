"""Opt-in bilateral loading tilt for frozen seven-state contact-prior logits.

The loading indicator is state != 0. Fine-state semantics and native logits are
unchanged. Categories must be supplied explicitly from the documented vocabulary.
"""
import json
from pathlib import Path
import torch

CATEGORIES = ('hopping_jumping', 'running', 'stairs', 'stationary_other', 'walking')
WEIGHTS = Path(__file__).with_name('contact_loading_prior_v1.json')

def load_weights(device=None, dtype=torch.float32):
    return torch.tensor(json.loads(WEIGHTS.read_text())['weights'], device=device, dtype=dtype)

def loading_bias(weights, categories, transitions):
    """Return [B,T-1,4,4] logit tilts for the joint binary loading states."""
    if transitions < 1:
        raise ValueError('at least one transition is required')
    ids = torch.tensor([CATEGORIES.index(c) for c in categories], device=weights.device)
    effects = weights[0] + (weights[1:] - weights[1:].mean(0))[ids]
    phase = torch.linspace(-1, 1, transitions, device=weights.device, dtype=weights.dtype)
    return effects[:, 0, None] + phase[None, :, None, None] * effects[:, 1, None]

def sample_paths(native_init, native_edges, bias, uniforms):
    """Sample fine states [B,draw,2,T] with supplied common uniforms [B,draw,T].

    Native logits have shapes [B,2,7] and [B,2,T-1,7,7].
    """
    b, feet, edges, k, k2 = native_edges.shape
    if feet != 2 or k != 7 or k2 != 7 or native_init.shape != (b, 2, 7):
        raise ValueError('expected two seven-state feet')
    if bias.shape != (b, edges, 4, 4) or uniforms.shape[0] != b or uniforms.shape[-1] != edges + 1:
        raise ValueError('incompatible bias or uniform shape')
    if ((uniforms < 0) | (uniforms >= 1)).any():
        raise ValueError('uniforms must lie in [0,1)')
    device = native_init.device
    bins = torch.tensor([2 * int(l > 0) + int(r > 0) for l in range(7) for r in range(7)], device=device)
    def draw(lp, u):
        return (u[..., None] > lp.exp().cumsum(-1)).sum(-1).clamp_max(48)
    start = (native_init[:, 0, :, None] + native_init[:, 1, None, :]).reshape(b, 49).log_softmax(-1)
    cur = draw(start[:, None].expand(-1, uniforms.shape[1], -1), uniforms[:, :, 0])
    path = [cur]
    batch = torch.arange(b, device=device)[:, None]
    for t in range(edges):
        base = (native_edges[batch, 0, t, cur // 7, :, None] +
                native_edges[batch, 1, t, cur % 7, None, :]).reshape(b, uniforms.shape[1], 49)
        tilt = bias[:, t][batch, bins[cur]][..., bins]
        cur = draw((base + tilt).log_softmax(-1), uniforms[:, :, t + 1])
        path.append(cur)
    states = torch.stack(path, -1)
    return torch.stack((states // 7, states % 7), dim=2)
