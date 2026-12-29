"""Verify exact update counts, checkpoint positions, and paired training inputs."""
import json
from pathlib import Path

import torch

ROOT = Path("/disk2/janine/mardm_matched_air_height_continuation")
STEPS = tuple(range(2001, 2101))
TRACE_KEYS = ("data_sha256", "indices_sha256", "timestep_sha256", "states_sha256",
              "geometry_sha256", "forward_rng_before", "forward_rng_after")
COMMON = ("reconstruction", "height", "pitch", "velocity", "penetration")


def read_arm(name):
    out = ROOT / name
    rows = [json.loads(line) for line in (out / "training.jsonl").read_text().splitlines()]
    if [r["step"] for r in rows] != list(STEPS):
        raise RuntimeError(f"{name} completed {len(rows)} updates or has a step gap")
    cfg = json.loads((out / "config.json").read_text())
    return out, rows, cfg


def main():
    p0, r0, c0 = read_arm("P0")
    p1, r1, c1 = read_arm("P1")
    for config, enabled in ((c0, False), (c1, True)):
        if config["include_air_height"] is not enabled or config["steps"] != 2100:
            raise RuntimeError("arm objective or stopping step mismatch")
    paired = []
    max_common = 0.0
    max_total_identity = 0.0
    for a, b in zip(r0, r1):
        if a["step"] != b["step"]:
            raise RuntimeError("global update mismatch")
        for key in TRACE_KEYS:
            if a[key] != b[key]:
                raise RuntimeError(f"paired input mismatch at {a['step']} for {key}")
        if a["include_air_height"] or not b["include_air_height"]:
            raise RuntimeError("incorrect objective flag in training log")
        common = [abs(a["reconstruction"] - b["reconstruction"])] + [
            abs(a["components"][k] - b["components"][k]) for k in COMMON[1:]
        ]
        max_common = max(max_common, *common)
        error = abs((b["objective"] - a["objective"]) - b["air_height"])
        max_total_identity = max(max_total_identity, error)
        paired.append({"step": a["step"], "air_height": b["air_height"],
                       "objective_delta": b["objective"] - a["objective"],
                       "identity_abs_error": error})
    if max_common > 1e-3 or max_total_identity > 1e-2:
        raise RuntimeError(f"common objective or AIR difference mismatch: {max_common}, {max_total_identity}")

    milestones = {}
    for step in (2025, 2050, 2100):
        pair = {}
        for name, out in (("P0", p0), ("P1", p1)):
            path = out / f"step_{step:04d}.pt"
            if not path.exists():
                raise RuntimeError(f"missing checkpoint {path}")
            ck = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
            if ck["total_it"] != step or ck["epoch"] != 6 or ck["offset"] != 5440 + (step - 2000) * 64:
                raise RuntimeError(f"checkpoint position mismatch at {name}/{step}")
            pair[name] = {"path": str(path), "total_it": ck["total_it"],
                          "epoch": ck["epoch"], "offset": ck["offset"],
                          "scheduler_last_epoch": ck["scheduler"]["last_epoch"],
                          "optimizer_state_count": len(ck["opt_mardm"]["state"])}
            del ck
        milestones[str(step)] = pair
    result = {
        "updates_per_arm": len(STEPS), "global_step_range": [2001, 2100],
        "paired_training_input_hashes_equal_for_all_updates": True,
        "max_common_component_abs_difference": max_common,
        "max_objective_delta_minus_air_nll_abs_error": max_total_identity,
        "P0_clipping_frequency": sum(row["clipping_activated"] for row in r0),
        "P1_clipping_frequency": sum(row["clipping_activated"] for row in r1),
        "P0_gradient_norm_range": [min(r["preclip_grad_norm"] for r in r0), max(r["preclip_grad_norm"] for r in r0)],
        "P1_gradient_norm_range": [min(r["preclip_grad_norm"] for r in r1), max(r["preclip_grad_norm"] for r in r1)],
        "learning_rate": c0["lr"], "milestones": milestones,
        "paired_air_trace": paired,
    }
    out = Path(__file__).resolve().parent / "results/training_pair_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
