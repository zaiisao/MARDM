"""Use the corrected prescribed-plan adapter for continuation checkpoints."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/prescribed-contact-execution"))
import run_prescribed_contact as panel
import generate_mature_pair as historical

OUTPUT = Path("/disk2/janine/mardm_matched_air_height_continuation/eval")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("P0", "P1"), required=True)
    ap.add_argument("--step", type=int, choices=(2025, 2050, 2100), required=True)
    ap.add_argument("--weights", choices=("raw", "ema"), default="raw")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--plan", choices=tuple(panel.PLANS))
    ap.add_argument("--seed", type=int, choices=panel.SEEDS)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU generation")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    model, ae, posterior, stats, _, _ = historical.load_historical_runtime("P", "raw", device)
    checkpoint_hash = sha256(args.checkpoint)
    ck = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False, mmap=True)
    if int(ck["total_it"]) != args.step:
        raise RuntimeError(f"checkpoint step mismatch: {ck['total_it']} != {args.step}")
    key = {"raw": "mardm", "ema": "ema_mardm"}[args.weights]
    missing, unexpected = model.load_state_dict(ck[key], strict=False)
    if unexpected or any(not name.startswith("clip_model.") for name in missing):
        raise RuntimeError(f"continuation checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    del ck
    model.eval().requires_grad_(False)

    expected = {"value": None}
    calls = {"count": 0}
    original = model.contact_condition
    def checked(geometry, states, token_count):
        if expected["value"] is None or not torch.equal(states, expected["value"]):
            raise RuntimeError("generator did not receive the exact prescribed contact tensor")
        calls["count"] += 1
        return original(geometry, states, token_count)
    model.contact_condition = checked
    try:
        names = [args.plan] if args.plan else list(panel.PLANS)
        seeds = [args.seed] if args.seed else list(panel.SEEDS)
        for name in names:
            caption, states = panel.expand(name)
            expected["value"] = torch.as_tensor(states[None], device=device, dtype=torch.long)
            for seed in seeds:
                before = calls["count"]
                result = panel.generate_one(model, ae, posterior, name, seed, device, stats)
                if calls["count"] == before:
                    raise RuntimeError("prescribed contact was not observed during generation")
                result.update({
                    "caption": np.asarray(caption, dtype="U"),
                    "seed": np.asarray(seed, dtype=np.int64),
                    "arm": np.asarray(args.arm, dtype="U"),
                    "weights": np.asarray(args.weights, dtype="U"),
                    "step": np.asarray(args.step, dtype=np.int64),
                    "checkpoint_sha256": np.asarray(checkpoint_hash, dtype="U"),
                })
                dest = OUTPUT / args.weights / f"step_{args.step:04d}" / f"arm_{args.arm}" / name
                dest.mkdir(parents=True, exist_ok=True)
                path = dest / f"seed_{seed}.npz"
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **result)
                tmp.replace(path)
                print(json.dumps({"arm": args.arm, "step": args.step, "weights": args.weights,
                    "plan": name, "seed": seed, "checkpoint_sha256": checkpoint_hash,
                    "contact_calls": calls["count"] - before, "device": torch.cuda.get_device_name(device),
                    "output": str(path)}), flush=True)
    finally:
        model.contact_condition = original


if __name__ == "__main__":
    main()
