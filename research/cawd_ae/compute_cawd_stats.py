"""Compute CAWD (lambda=0.10) normalization statistics from HumanML3D train split only."""

import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from utils.cawd import DEFAULT_LAMBDA, ric_to_cawd


def main():
    data_root = Path("/disk4/jaehoon/HumanML3D")
    motion_dir = data_root / "new_joint_vecs"
    out_dir = ROOT / "research" / "cawd_ae" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ids = [l.strip() for l in (data_root / "train.txt").read_text().splitlines() if l.strip()]
    window_size = 64
    rng = np.random.default_rng(3407)

    sum_out = np.zeros(67, dtype=np.float64)
    sq_out = np.zeros(67, dtype=np.float64)
    n_out = 0

    sum_term = np.zeros(67, dtype=np.float64)
    sq_term = np.zeros(67, dtype=np.float64)
    n_term = 0

    used = 0
    for mid in train_ids:
        fpath = motion_dir / f"{mid}.npy"
        if not fpath.exists():
            continue
        arr = np.load(fpath)[:, :67]
        if arr.shape[0] < window_size:
            continue
        used += 1
        max_s = arr.shape[0] - window_size
        n_crops = min(3, max(1, arr.shape[0] // window_size))
        starts = rng.integers(0, max_s + 1, size=n_crops) if max_s > 0 else [0]
        crops = np.stack([arr[s : s + window_size] for s in starts], axis=0)
        with torch.no_grad():
            y = ric_to_cawd(torch.from_numpy(crops).double(), lam=DEFAULT_LAMBDA).numpy()

        y_out = y[:, :-1].reshape(-1, 67)
        y_term = y[:, -1].reshape(-1, 67)
        sum_out += y_out.sum(axis=0)
        sq_out += (y_out ** 2).sum(axis=0)
        n_out += y_out.shape[0]
        sum_term += y_term.sum(axis=0)
        sq_term += (y_term ** 2).sum(axis=0)
        n_term += y_term.shape[0]

    mean = np.stack([sum_out / n_out, sum_term / n_term], axis=0).astype(np.float32)
    std = np.stack([
        np.sqrt(np.maximum(sq_out / n_out - (sum_out / n_out) ** 2, 1e-12)),
        np.sqrt(np.maximum(sq_term / n_term - (sum_term / n_term) ** 2, 1e-12)),
    ], axis=0).astype(np.float32)

    np.savez(out_dir / "cawd_stats.npz", mean=mean, std=std, lam=np.array(DEFAULT_LAMBDA, dtype=np.float32))
    diag = {
        "lambda": DEFAULT_LAMBDA,
        "train_motions_used": used,
        "n_outgoing_frames": int(n_out),
        "n_terminal_frames": int(n_term),
        "outgoing_min_std": float(std[0].min()),
        "outgoing_max_std": float(std[0].max()),
        "terminal_min_std": float(std[1].min()),
        "terminal_max_std": float(std[1].max()),
    }
    (out_dir / "cawd_stats_diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n")
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
