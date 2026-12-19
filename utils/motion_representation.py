"""Canonical conversion boundaries between dataset RIC, AE space and physical RIC."""
import hashlib
import json
from pathlib import Path
import torch
from utils.cawd_adapter import CAWDAdapter


class MotionRepresentation:
    def __init__(self, kind="ric", stats=None):
        if kind not in ("ric", "cawd"):
            raise ValueError("unknown motion representation")
        if kind == "cawd" and stats is None:
            raise ValueError("CAWD requires fitted normalization statistics")
        self.kind = kind
        self.adapter = CAWDAdapter(stats, lam=0.10) if kind == "cawd" else None

    def encode(self, ae, normalized_ric, lengths, mean, std):
        if self.adapter is None:
            return ae.encode(normalized_ric)
        self.adapter.to(normalized_ric.device)
        raw = normalized_ric * std + mean
        return ae.encode(self.adapter.encode_ric_to_cawd_norm(raw, lengths))

    def decode(self, ae, latents, token_lengths, mean, std):
        decoded = ae.decode_for_valid_lengths(latents, token_lengths)
        if decoded.shape[-1] != 67:
            decoded = decoded.transpose(1, 2)
        if self.adapter is None:
            return decoded
        self.adapter.to(latents.device)
        lengths = torch.as_tensor(token_lengths, device=latents.device) * ae.temporal_stride
        raw = self.adapter.decode_cawd_norm_to_ric(decoded, lengths)
        result = (raw - mean) / std
        valid = torch.arange(result.shape[1], device=result.device)[None] < lengths[:, None]
        return torch.where(valid[..., None], result, torch.zeros_like(result))

    def decoder(self, ae, token_lengths, mean, std):
        return lambda z: self.decode(ae, z, token_lengths, mean, std)

    def world_joints(self, ae, latents, token_lengths, mean, std):
        from utils.motion_process import recover_from_ric
        return recover_from_ric(self.decode(ae, latents, token_lengths, mean, std) * std + mean, 22)


def verify_representation_manifest(path, representation, artifacts):
    """Bind otherwise shape-compatible checkpoints to their representation."""
    manifest = json.loads(Path(path).read_text())
    if manifest["representation"] != representation:
        raise ValueError("representation manifest mismatch")
    for name, filename in artifacts.items():
        digest = hashlib.sha256()
        with open(filename, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        if manifest["sha256"].get(name) != digest.hexdigest():
            raise ValueError("representation checkpoint mismatch: " + name)
