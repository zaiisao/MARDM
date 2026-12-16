#!/usr/bin/env python3
"""Build recorded-motion P3 conditions for the matched causal intervention screen."""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.PhysMARD import physmard_manuscript
from models.foot_contact.p3_conditioner import P3PosteriorConditioner

PANEL = ROOT / 'research/historical-physical-evaluation/dev_panel_256.json'
ARRAYS = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated')
SOURCE = Path('/tmp/physmard_validation_source_20261203')
DATA = Path('/disk4/jaehoon/HumanML3D')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--posterior', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=16)
    args = p.parse_args()
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError(f'CUDA unavailable: {device}')
    torch.cuda.set_device(device)
    torch.manual_seed(2026121602); torch.cuda.manual_seed_all(2026121602)
    random.seed(2026121602); np.random.seed(2026121602)

    rows = sorted(json.loads(PANEL.read_text())['items'], key=lambda r: int(r['panel_index']))
    ref = np.load(ARRAYS/'validation_reference_panel_256.npz', allow_pickle=False)
    eval_mean = np.load(SOURCE/'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
    eval_std = np.load(SOURCE/'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    train_mean = np.load(DATA/'Mean.npy').astype(np.float32)
    train_std = np.load(DATA/'Std.npy').astype(np.float32)
    physical = ref['normalized_motions'] * eval_std[None, None] + eval_mean[None, None]
    normalized = (physical - train_mean[None, None]) / train_std[None, None]
    model = physmard_manuscript(ae_dim=512, cond_mode='text', prediction='xstart',
        use_kl=False, contact_conditioning=True, contact_attention_mode='aligned_local').to(device).eval()
    model.requires_grad_(False)
    p3 = P3PosteriorConditioner(args.posterior, args.config, device)
    geometry = np.zeros((len(rows), 12), dtype=np.float32)
    states = np.zeros((len(rows), 2, 196), dtype=np.int16)
    lengths = ref['lengths'].astype(np.int32)
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            stop = min(len(rows), start + args.batch_size)
            captions = [rows[i]['caption'] for i in range(start, stop)]
            text = model.encode_text(captions)
            motion = torch.as_tensor(normalized[start:stop], device=device, dtype=torch.float32)
            frame_lengths = torch.as_tensor(lengths[start:stop], device=device, dtype=torch.long)
            g, s = p3.sample(motion, frame_lengths, text,
                torch.as_tensor(train_mean, device=device), torch.as_tensor(train_std, device=device))
            geometry[start:stop] = g.cpu().numpy()
            states[start:stop, :, :s.shape[-1]] = s.cpu().numpy().astype(np.int16)
            print(f'P3 conditions: {stop}/{len(rows)}', flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, geometry=geometry, contact_states=states, lengths=lengths,
        motion_ids=ref['motion_ids'], panel_indices=np.arange(len(rows)),
        captions=ref['captions'])
    print(f'SAVED {out}', flush=True)


if __name__ == '__main__':
    main()
