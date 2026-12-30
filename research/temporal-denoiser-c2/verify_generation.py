"""Exact zero-adapter raw/EMA prescribed-generation parity on one fixed plan."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/human-rewrite-gradient-conflict"))
sys.path.insert(0, str(ROOT / "research/prescribed-contact-execution"))
sys.path.insert(0, str(ROOT / "research/temporal-denoiser-c2"))
import run as training
import run_prescribed_contact as panel
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from temporal_adapter import make_adapter

CKPT = Path("/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt")


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--out", type=Path, required=True); args = ap.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    torch.cuda.set_device(device); torch.set_num_threads(2)
    ck = torch.load(str(CKPT), map_location="cpu", weights_only=False, mmap=True)
    ae = AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(torch.load(training.AE, map_location="cpu", weights_only=False)["ae"], strict=True)
    ae.to(device).eval().requires_grad_(False)
    post = ContactModel(); post.load_state_dict(torch.load(training.POST, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    post.to(device).eval().requires_grad_(False)
    model = MARDM_models["MARDM-DDPM-XL"](ae_dim=ae.output_emb_width, cond_mode="text",
        temporal_stride=ae.temporal_stride, contact_model=post).to(device)
    plan, seed = "02_lift_left_early", panel.SEEDS[0]
    _, prescribed = panel.expand(plan)
    expected = torch.as_tensor(prescribed[None], device=device, dtype=torch.long)
    stats = (np.load(training.NORMALIZER / "Mean.npy"), np.load(training.NORMALIZER / "Std.npy"))
    rows = {}
    for weights, key in (("raw", "mardm"), ("ema", "ema_mardm")):
        model.DiffMLPs.net.temporal_adapter = None
        missing, unexpected = model.load_state_dict(ck[key], strict=False)
        if unexpected or any(not n.startswith("clip_model.") for n in missing):
            raise RuntimeError(f"checkpoint mismatch for {weights}: {missing}/{unexpected}")
        model.eval()
        original = model.contact_condition; calls = []
        def checked(geometry, states, token_count):
            if not torch.equal(states, expected): raise RuntimeError("prescribed states changed before generator")
            calls.append(int(token_count)); return original(geometry, states, token_count)
        model.contact_condition = checked
        baseline = panel.generate_one(model, ae, post, plan, seed, device, stats)
        baseline_calls = len(calls)
        arms = {}
        for arm in "ABC":
            adapter = make_adapter(arm, model.DiffMLPs.net.model_channels).to(device)
            model.DiffMLPs.net.temporal_adapter = adapter
            before = len(calls)
            result = panel.generate_one(model, ae, post, plan, seed, device, stats)
            if len(calls) - before != 18: raise RuntimeError("expected 18 prescribed conditioning calls")
            comparisons = {name: {"max_abs": float(np.max(np.abs(result[name] - baseline[name]))) if result[name].size else 0.0,
                                  "equal": bool(np.array_equal(result[name], baseline[name]))}
                           for name in ("native", "world", "states", "geometry", "posterior_learned", "posterior_uniform")}
            if any(not item["equal"] for item in comparisons.values()):
                raise RuntimeError(f"zero-residual generation parity failure {weights}/{arm}: {comparisons}")
            arms[arm] = {"comparisons": comparisons, "prescribed_contact_calls": 18,
                         "adapter_parameters": sum(p.numel() for p in adapter.parameters())}
        model.contact_condition = original
        rows[weights] = arms
    result = {"device": torch.cuda.get_device_name(device), "plan": plan, "seed": seed,
              "initial_generation_exact": True, "results": rows,
              "checkpoint_sha256": training.sha256_file(CKPT), "evaluation_protocol": "18 MAR passes, CFG 1, temperature 1, prescribed states"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
