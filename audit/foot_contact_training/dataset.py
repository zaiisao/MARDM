"""HumanML3D joint/caption loading for standalone contact-posterior fitting."""
from pathlib import Path

import numpy as np
import torch

from ..geometry import FPS, foot_frame
from ..inference import FOOT_JOINTS


def captions_for(data_root, clip_id):
    path = Path(data_root) / "texts" / f"{clip_id}.txt"
    if not path.exists():
        raise FileNotFoundError(f"missing HumanML3D captions for {clip_id}: {path}")
    return [fields[0].strip() for line in path.read_text().splitlines()
            if (fields := line.split("#")) and fields[0].strip()]


def select_ids(data_root, split, count, seed):
    data_root = Path(data_root)
    ids = [x.strip() for x in (data_root / f"{split}.txt").read_text().splitlines() if x.strip()]
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    valid = []
    for clip_id in ids:
        path = data_root / "new_joints" / f"{clip_id}.npy"
        if path.exists():
            joints = np.load(path, mmap_mode="r")
            if joints.ndim == 3 and joints.shape[1:] == (22, 3) and len(joints) >= 4:
                valid.append(clip_id)
        if len(valid) >= count:
            break
    if len(valid) != count:
        raise RuntimeError(f"{split}: requested {count} valid clips, found {len(valid)}")
    return valid


def load_rows(data_root, ids):
    data_root = Path(data_root)
    rows, captions = [], []
    for clip_id in ids:
        joints = np.load(data_root / "new_joints" / f"{clip_id}.npy").astype(np.float32)
        caption = captions_for(data_root, clip_id)[0]
        captions.append(caption)
        for side_id, (side, (ankle_id, toe_id)) in enumerate(FOOT_JOINTS.items()):
            rows.append({"clip": clip_id, "side": side, "side_id": side_id,
                         "ankle": joints[:, ankle_id], "toe": joints[:, toe_id],
                         "caption": caption})
    return rows, captions


def collate(rows, indices, text_embeddings, device):
    selected = [rows[i] for i in indices]
    frames = max(len(row["ankle"]) for row in selected)

    def padded(key):
        values = []
        for row in selected:
            value = row[key]
            if len(value) < frames:
                value = np.concatenate((value, np.repeat(value[-1:], frames - len(value), axis=0)))
            values.append(value)
        return torch.as_tensor(np.stack(values), dtype=torch.float32, device=device)

    return {
        "ankle": padded("ankle"), "toe": padded("toe"),
        "lengths": torch.tensor([len(row["ankle"]) for row in selected], dtype=torch.long, device=device),
        "sides": torch.tensor([row["side_id"] for row in selected], dtype=torch.long, device=device),
        "text": torch.stack([text_embeddings[row["clip"]] for row in selected]).to(device),
    }


def feature_statistics(rows):
    """Compute the reference 15D geometry-encoder feature mean and standard deviation."""
    values = []
    for row in rows:
        ankle = torch.from_numpy(row["ankle"])
        toe = torch.from_numpy(row["toe"])
        d, n, _, pitch = foot_frame(ankle[None], toe[None])
        velocity = FPS * (ankle[1:, :][:, [0, 2]] - ankle[:-1, :][:, [0, 2]])
        # Match geometry_features(): frame zero reuses the first valid interval.
        # Every training row has at least four frames, as enforced by select_ids().
        velocity = torch.cat((velocity[:1], velocity), dim=0)
        features = torch.cat((ankle, toe, d[0], n[0], pitch[0], velocity), -1)
        values.append(features)
    features = torch.cat(values)
    return features.mean(0), features.std(0).clamp_min(1e-4)


def encode_captions(captions, device):
    """Encode unique captions with the frozen OpenAI CLIP ViT-B/32 text encoder."""
    import clip

    model, _ = clip.load("ViT-B/32", device=device, jit=False)
    model.eval().requires_grad_(False)
    result = {}
    captions = list(dict.fromkeys(captions))
    with torch.no_grad():
        for start in range(0, len(captions), 64):
            part = captions[start:start + 64]
            tokens = clip.tokenize(part, truncate=True).to(device)
            vectors = model.encode_text(tokens).float()
            for caption, vector in zip(part, vectors):
                result[caption] = vector.cpu()
    del model
    return result


def text_embeddings_by_clip(rows, caption_vectors):
    return {row["clip"]: caption_vectors[row["caption"]] for row in rows}
