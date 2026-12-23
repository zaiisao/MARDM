"""The selected intrinsic representation. Unnormalized Motion67-sized clips.
Pass numpy arrays to encode and use tensors for first-order decoder derivatives.
"""

from chain import Config, encode as _encode, decode as _decode
import torch

CONFIG = Config(
    ka=0.0,
    hip=0.0,
    carry=1.2,
    amp=-0.45,
    footing=1.25,
    smooth=0.25,
    curb=0.6,
    scheme="blend",
    tilt=0.25,
    lens="close",
    reserve=0.0,
    passes=7,
    stiffness=0.75,
    aim=0.15,
    upper_damp=0.6,
    minbend=0.02,
)


def encode(raw_ric):
    """Crop to valid length first. Return the 67 unnormalized channels."""
    return _encode(raw_ric, CONFIG)


def _read(y, raw, xyz):
    if y.ndim != 2 or y.shape[1] != 67 or not len(y):
        raise ValueError("Expected a nonempty [T,67] clip")
    if torch.is_tensor(y) and not y.is_floating_point():
        raise TypeError("Expected floating point code")
    if not torch.is_tensor(y):
        import numpy as np

        if y.dtype.kind != "f":
            raise TypeError("Expected floating point code")
    return _decode(y, CONFIG, fixed=not raw, world=xyz)


def world(y):
    """The constrained motion, [T,22,3] in metres. No padding."""
    return _read(y, False, True)


def decode(y, *, raw=False):
    """Export [T,67] RIC. raw=True inverts the data encoding for round-trip tests only.
    The raw output bypasses the fixed-length skeleton. Only feed the default to evaluation.
    """
    return _read(y, raw, False)


def batch(y, lengths):
    if y.ndim != 3 or len(lengths) != len(y):
        raise ValueError("Expected padded inputs and lengths")
    res = []
    for seq, t in zip(y, lengths):
        n = int(t)
        if not 0 < n <= len(seq):
            raise ValueError("Invalid clip length")
        w = world(seq[:n])
        res.append(torch.cat([w, w.new_zeros((len(seq) - n, 22, 3))]))
    return torch.stack(res)
