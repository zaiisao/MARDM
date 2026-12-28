"""Parameter-level raw/EMA contact-conditioning audit for matched checkpoints."""
import argparse
import csv
import json
from pathlib import Path

import torch


KEYS = {
    "physical_embed.weight": "DiffMLPs.net.physical_embed.weight",
    "cond_embed.weight": "DiffMLPs.net.cond_embed.weight",
    "time_embed.first.weight": "DiffMLPs.net.time_embed.mlp.0.weight",
    "input_proj.weight": "DiffMLPs.net.input_proj.weight",
    "res_block_0.mlp_0.weight": "DiffMLPs.net.res_blocks.0.mlp.0.weight",
    "final_layer.linear.weight": "DiffMLPs.net.final_layer.linear.weight",
}
STEPS = (0, 100, 500, 1000, 2000)


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def values(t):
    x = t.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
    norm = float(torch.linalg.vector_norm(x))
    return x, {"frobenius_norm": norm, "rms": float(torch.sqrt(torch.mean(x.square())))}


def compare(t, e, init_t, init_e):
    x, sx = values(t)
    y, sy = values(e)
    ix, _ = values(init_t)
    iy, _ = values(init_e)
    dx = float(torch.linalg.vector_norm(x - ix))
    dy = float(torch.linalg.vector_norm(y - iy))
    denom = float(torch.linalg.vector_norm(x) * torch.linalg.vector_norm(y))
    return {
        "raw": sx,
        "ema": sy,
        "raw_to_ema_norm_ratio": sx["frobenius_norm"] / sy["frobenius_norm"] if sy["frobenius_norm"] else None,
        "raw_to_ema_cosine": float(torch.clamp(torch.dot(x, y) / denom, -1.0, 1.0)) if denom else None,
        "raw_displacement_from_init": dx,
        "ema_displacement_from_init": dy,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    paths = {
        arm: {step: a.root / ("reconstruction" if arm == "A" else "physics_c_0.0003890523122530724") / f"step_{step:04d}.pt"
              for step in STEPS}
        for arm in ("A", "B")
    }
    initial = {}
    rows = []
    result = {"steps": list(STEPS), "checkpoint_sha256": {},
              "columns": {"contact_state_columns_0_55": "2 feet x 4 frame slots x 7 states",
                          "geometry_columns_56_67": "2 feet x 6 geometry values"}, "rows": []}
    for arm in ("A", "B"):
        for step in STEPS:
            path = paths[arm][step]
            if not path.is_file():
                raise FileNotFoundError(path)
            ck = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
            result["checkpoint_sha256"][f"{arm}:{step}"] = sha256(path)
            raw, ema = ck["mardm"], ck["ema_mardm"]
            if step == 0:
                initial[arm] = {name: (raw[key].clone(), ema[key].clone()) for name, key in KEYS.items()}
            for name, key in KEYS.items():
                if key not in raw or key not in ema:
                    raise KeyError(f"{key} absent from {arm} step {step}")
                if name == "physical_embed.weight":
                    # Model layout: 2 feet x 4 frame slots x 7 states, then 2 x 6 geometry.
                    slices = {"all": slice(None), "contact_state_columns_0_55": slice(0, 56),
                              "geometry_columns_56_67": slice(56, 68)}
                    if raw[key].shape[1] != 68:
                        raise ValueError(f"expected 68 physical columns, got {raw[key].shape}")
                else:
                    slices = {"all": slice(None)}
                for group, sl in slices.items():
                    ir, ie = initial[arm][name]
                    row = {"arm": arm, "step": step, "parameter": name, "group": group,
                           **compare(raw[key][..., sl], ema[key][..., sl], ir[..., sl], ie[..., sl])}
                    rows.append(row)
            del ck
    result["rows"] = rows
    (a.out / "raw_ema_parameter_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    fields = ["arm", "step", "parameter", "group", "raw_norm", "raw_rms", "ema_norm", "ema_rms",
              "raw_to_ema_norm_ratio", "raw_to_ema_cosine", "raw_displacement_from_init", "ema_displacement_from_init"]
    with (a.out / "raw_ema_parameter_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for row in rows:
            w.writerow({"arm": row["arm"], "step": row["step"], "parameter": row["parameter"], "group": row["group"],
                        "raw_norm": row["raw"]["frobenius_norm"], "raw_rms": row["raw"]["rms"],
                        "ema_norm": row["ema"]["frobenius_norm"], "ema_rms": row["ema"]["rms"],
                        **{k: row[k] for k in fields[8:]}})
    print(json.dumps({"rows": len(rows), "out": str(a.out), "sha256": result["checkpoint_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
