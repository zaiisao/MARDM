"""Build full official HumanML3D train/val/test cache with all valid captions & segment slicing.

Uses:
  - Every valid motion in official train.txt (including mirrored M* entries)
  - Official source-disjoint val.txt and test.txt
  - All valid caption lines per motion, honoring non-zero start#end timestamps
  - Frozen CLIP ViT-B/32 embeddings computed ONCE per unique caption string

Saves compact cache to /disk3/jaehoon/full_dataset_contact_20261221/
and audit report to research/full_dataset_contact_training/DATA_MANIFEST.json.
"""

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import clip
from utils.motion_process import recover_from_ric

DATA_ROOT = Path("/disk4/jaehoon/HumanML3D")
STORE = Path("/disk3/jaehoon/full_dataset_contact_20261221")
OUT_DIR = ROOT / "research" / "full_dataset_contact_training"

LEFT_ANKLE, LEFT_TOE = 7, 10
RIGHT_ANKLE, RIGHT_TOE = 8, 11
FPS = 20.0
LAT_RE = re.compile(r"\b(left|right)\b", re.IGNORECASE)


def source_id_of(mid: str) -> str:
    return mid[1:] if mid.startswith("M") else mid


def check_foot_validity(w: np.ndarray) -> str | None:
    if len(w) < 2:
        return "too_short_lt2"
    if not np.isfinite(w).all():
        return "nonfinite_world"
    for ai, ti in ((LEFT_ANKLE, LEFT_TOE), (RIGHT_ANKLE, RIGHT_TOE)):
        d = w[:, ti] - w[:, ai]
        ln = np.linalg.norm(d, axis=-1)
        if (ln < 1e-4).any():
            return "zero_length_foot"
        if (np.abs(d[:, 1]) / np.maximum(ln, 1e-6) > 0.99).any():
            return "vertical_foot"
    return None


def parse_captions(text_path: Path, full_len: int):
    """Parse all valid caption lines from HumanML3D texts/<id>.txt.

    Format: <caption_text>#<pos_tokens>#<start_sec>#<end_sec>
    Returns list of (caption_str, start_frame, end_frame, is_segment, is_laterality).
    """
    out = []
    for raw in text_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("#")
        cap = parts[0].strip()
        if not cap:
            continue
        start_f, end_f, is_seg = 0, full_len, False
        if len(parts) >= 4:
            try:
                t0 = float(parts[2])
                t1 = float(parts[3])
            except ValueError:
                t0, t1 = 0.0, 0.0
            if not (np.isfinite(t0) and np.isfinite(t1)):
                t0, t1 = 0.0, 0.0
            if t0 > 0.0 or t1 > 0.0:
                s0 = max(0, int(round(t0 * FPS)))
                s1 = full_len if t1 <= 0.0 else min(full_len, int(round(t1 * FPS)))
                if s1 - s0 >= 2:
                    start_f, end_f, is_seg = s0, s1, True
                else:
                    continue
        is_lat = bool(LAT_RE.search(cap))
        out.append((cap, start_f, end_f, is_seg, is_lat))
    return out


def process_split(split_name: str, split_file: str, cap_to_id: dict, all_caps: list):
    ids = [l.strip() for l in (DATA_ROOT / split_file).read_text().splitlines() if l.strip()]
    excl = Counter()
    orig_sources = set()
    mirrored_entries = 0
    motions = []
    # For each motion index, store list of (cap_id, start_f, end_f, is_seg, is_lat)
    pairs = []
    total_frames = 0
    n_seg_pairs = 0
    n_lat_pairs = 0
    max_len = 0
    min_len = 10**9

    for mid in ids:
        vp = DATA_ROOT / "new_joint_vecs" / f"{mid}.npy"
        tp = DATA_ROOT / "texts" / f"{mid}.txt"
        if not vp.exists():
            excl["missing_motion_file"] += 1
            continue
        if not tp.exists():
            excl["missing_text_file"] += 1
            continue
        arr = np.load(vp)
        if arr.ndim != 2 or arr.shape[1] < 67:
            excl["bad_motion_shape"] += 1
            continue
        arr67 = arr[:, :67].astype(np.float32)
        if not np.isfinite(arr67).all():
            excl["nonfinite_features"] += 1
            continue
        if len(arr67) < 2:
            excl["too_short_lt2"] += 1
            continue

        w = recover_from_ric(torch.from_numpy(arr67).unsqueeze(0), 22)[0].numpy()
        reason = check_foot_validity(w)
        if reason is not None:
            excl[reason] += 1
            continue

        parsed = parse_captions(tp, len(w))
        if not parsed:
            excl["no_valid_captions"] += 1
            continue

        m_idx = len(motions)
        motions.append({
            "mid": mid,
            "src": source_id_of(mid),
            "mirrored": mid.startswith("M"),
            "len": int(len(w)),
            "la": torch.from_numpy(w[:, LEFT_ANKLE].astype(np.float32)),
            "lt": torch.from_numpy(w[:, LEFT_TOE].astype(np.float32)),
            "ra": torch.from_numpy(w[:, RIGHT_ANKLE].astype(np.float32)),
            "rt": torch.from_numpy(w[:, RIGHT_TOE].astype(np.float32)),
        })
        orig_sources.add(source_id_of(mid))
        if mid.startswith("M"):
            mirrored_entries += 1
        total_frames += len(w)
        max_len = max(max_len, len(w))
        min_len = min(min_len, len(w))

        m_pairs = []
        for cap, s0, s1, is_seg, is_lat in parsed:
            cid = cap_to_id.get(cap)
            if cid is None:
                cid = len(all_caps)
                cap_to_id[cap] = cid
                all_caps.append(cap)
            m_pairs.append((cid, s0, s1, is_seg, is_lat))
            if is_seg:
                n_seg_pairs += 1
            if is_lat:
                n_lat_pairs += 1
        pairs.append(m_pairs)

    n_pairs = sum(len(mp) for mp in pairs)
    stats = {
        "split_file": split_file,
        "total_ids_in_split": len(ids),
        "usable_motions": len(motions),
        "original_sources": len(orig_sources),
        "mirrored_entries": mirrored_entries,
        "total_valid_frames": int(total_frames),
        "total_hours_20fps": float(total_frames / FPS / 3600.0),
        "min_len": int(min_len) if motions else 0,
        "max_len": int(max_len),
        "total_caption_pairs": int(n_pairs),
        "segment_specific_pairs": int(n_seg_pairs),
        "explicit_laterality_pairs": int(n_lat_pairs),
        "exclusions": dict(excl),
    }
    print(f"[{split_name:5s}] usable={len(motions)}/{len(ids)} (src={len(orig_sources)}, mir={mirrored_entries}) | "
          f"pairs={n_pairs} (seg={n_seg_pairs}, lat={n_lat_pairs}) | "
          f"frames={total_frames} ({stats['total_hours_20fps']:.2f} h) | max_len={max_len}", flush=True)
    return {"motions": motions, "pairs": pairs, "stats": stats, "sources": orig_sources}


def main():
    t0 = time.time()
    STORE.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cap_to_id = {}
    all_caps = []
    tr = process_split("train", "train.txt", cap_to_id, all_caps)
    va = process_split("val", "val.txt", cap_to_id, all_caps)
    te = process_split("test", "test.txt", cap_to_id, all_caps)

    # Assert strict source disjointness
    assert tr["sources"].isdisjoint(va["sources"]), "Train/Val source overlap!"
    assert tr["sources"].isdisjoint(te["sources"]), "Train/Test source overlap!"
    assert va["sources"].isdisjoint(te["sources"]), "Val/Test source overlap!"

    print(f"\nEncoding {len(all_caps)} unique captions with frozen CLIP ViT-B/32 on {device}...", flush=True)
    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()
    embs = []
    bs = 512
    with torch.no_grad():
        for i in range(0, len(all_caps), bs):
            tok = clip.tokenize(all_caps[i:i + bs], truncate=True).to(device)
            e = clip_model.encode_text(tok).to(torch.float16).cpu()
            embs.append(e)
            if (i // bs) % 40 == 0:
                print(f"  encoded {min(i + bs, len(all_caps))}/{len(all_caps)} ({time.time() - t0:.1f}s)", flush=True)
    text_embs = torch.cat(embs, dim=0)  # [U, 512] fp16

    # Check unique caption strings per split
    def _uniq_caps(pairs):
        return len({p[0] for mp in pairs for p in mp})
    for name, sp in (("train", tr), ("val", va), ("test", te)):
        sp["stats"]["unique_captions"] = _uniq_caps(sp["pairs"])

    # Check explicit laterality unique captions
    lat_uniq = sum(1 for c in all_caps if LAT_RE.search(c))

    # Save compact cache (separate files so val/test load instantaneously)
    torch.save({"motions": tr["motions"], "pairs": tr["pairs"]}, STORE / "train_data.pt")
    torch.save({"motions": va["motions"], "pairs": va["pairs"]}, STORE / "val_data.pt")
    torch.save({"motions": te["motions"], "pairs": te["pairs"]}, STORE / "test_data.pt")
    torch.save({"text_embs_fp16": text_embs, "n_caps": len(all_caps)}, STORE / "caption_embs.pt")

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_root": str(DATA_ROOT),
        "cache_dir": str(STORE),
        "source_disjoint_verified": True,
        "total_unique_captions": len(all_caps),
        "total_unique_laterality_captions": int(lat_uniq),
        "train": tr["stats"],
        "val": va["stats"],
        "test": te["stats"],
    }
    (OUT_DIR / "DATA_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n=== FULL DATASET CACHE COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
