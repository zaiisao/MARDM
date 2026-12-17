#!/usr/bin/env python3
"""Recreate comparison baselines with the verified valid-length AE decode path."""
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
from models.AE import AE_models
from models.MARDM import MARDM_models

HIST = ROOT / 'research/historical-physical-evaluation'
PANEL = HIST / 'dev_panel_256.json'
ARCHIVES = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated')
OUTPUT = Path('/disk4/jaehoon/physmard_verified_20261217/generated')
DATA = Path('/disk4/jaehoon/HumanML3D')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
ORIGINAL = Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar')
XSTART48 = Path('/disk4/jaehoon/MARDM/analysis/xstart_pilot/runs/xstart_ext2/init_z0_48k_ema.tar')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=('AE_reconstruction_verified_decode',
        'Original_released_verified_decode', 'xstart_48k_ema_verified_decode'), required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--output-root', default=str(OUTPUT))
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError(f'CUDA unavailable for requested evaluation device {device}')
    torch.cuda.set_device(device)
    rows = sorted(json.loads(PANEL.read_text())['items'], key=lambda r: int(r['panel_index']))
    ref = np.load(ARCHIVES / 'validation_reference_panel_256.npz', allow_pickle=False)
    eval_mean = np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
    eval_std = np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    train_mean_np = np.load(DATA/'Mean.npy').astype(np.float32)
    train_std_np = np.load(DATA/'Std.npy').astype(np.float32)
    train_mean = torch.as_tensor(train_mean_np, device=device)
    train_std = torch.as_tensor(train_std_np, device=device)

    ae = AE_models['AE_Model'](input_width=67).to(device).eval()
    ae_blob = torch.load(AE_PATH, map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_blob['ae'], strict=True); del ae_blob
    ae.requires_grad_(False)
    model = None
    checkpoint = None
    if args.arm == 'Original_released_verified_decode':
        checkpoint = ORIGINAL
        blob = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', prediction='epsilon').to(device).eval()
        missing, unexpected = model.load_state_dict(blob['ema_mardm'], strict=False)
        if unexpected or any(not key.startswith('clip_model.') for key in missing):
            raise RuntimeError(f'original released checkpoint mismatch: {missing}, {unexpected}')
        del blob
    elif args.arm == 'xstart_48k_ema_verified_decode':
        checkpoint = XSTART48
        blob = torch.load(checkpoint, map_location='cpu', weights_only=False)
        state = blob.get('ema_mardm', blob.get('ema', blob.get('model', blob.get('mardm'))))
        if state is None:
            raise KeyError(f'no recognized EMA state in {checkpoint}; fields={list(blob)}')
        if blob.get('prediction', 'xstart') != 'xstart':
            raise ValueError(f'48k baseline must be direct-x0, got {blob.get("prediction")}')
        model = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', prediction='xstart').to(device).eval()
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or any(not key.startswith('clip_model.') for key in missing):
            raise RuntimeError(f'48k xstart checkpoint mismatch: {missing}, {unexpected}')
        del blob

    output = np.zeros((len(rows), 196, 67), dtype=np.float32)
    eval_mean_t = torch.as_tensor(eval_mean, device=device)
    eval_std_t = torch.as_tensor(eval_std, device=device)
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            ordered = sorted(batch, key=lambda r: len(r['tokens']) + 2, reverse=True)
            ids = [int(r['panel_index']) for r in ordered]
            lengths = torch.as_tensor([int(r['frames']) for r in ordered], device=device, dtype=torch.long)
            seed_all(int(ordered[0]['paired_generation_seed']))
            if args.arm == 'AE_reconstruction_verified_decode':
                eval_motion = torch.as_tensor(ref['normalized_motions'][ids], device=device)
                physical = eval_motion * eval_std_t[None, None] + eval_mean_t[None, None]
                normalized = (physical - train_mean[None, None]) / train_std[None, None]
                encoded = [ae.encode(normalized[i:i+1, :int(lengths[i])])
                           for i in range(len(ordered))]
                max_tokens = int((lengths // 4).max())
                latent = encoded[0].new_zeros((len(ordered), encoded[0].shape[1], max_tokens))
                for i, z in enumerate(encoded): latent[i, :, :z.shape[-1]] = z[0]
            else:
                latent = model.generate([r['caption'] for r in ordered], lengths // 4,
                    timesteps=18, cond_scale=4.5, temperature=1.0)
            decoded = ae.decode_for_valid_lengths(latent, lengths // 4).float()
            eval_norm = (decoded * train_std[None, None] + train_mean[None, None]
                         - eval_mean_t[None, None]) / eval_std_t[None, None]
            arr = np.zeros((len(ordered), 196, 67), dtype=np.float32)
            arr[:, :eval_norm.shape[1]] = eval_norm.cpu().numpy()
            for i, panel_index in enumerate(ids):
                arr[i, int(ordered[i]['frames']):] = 0
                output[panel_index] = arr[i]
            print(f'{args.arm}: {start + len(batch)}/{len(rows)}', flush=True)

    output_name = {'AE_reconstruction_verified_decode':'AE_reconstruction',
        'Original_released_verified_decode':'Original_released',
        'xstart_48k_ema_verified_decode':'xstart_48k_ema'}[args.arm]
    out_dir = Path(args.output_root) / output_name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / 'generated_dev_panel_256.npz'
    np.savez_compressed(path, normalized_motions=output,
        lengths=np.asarray([r['frames'] for r in rows], np.int32),
        captions=np.asarray([r['caption'] for r in rows]),
        motion_ids=np.asarray([r['motion_id'] for r in rows]),
        categories=np.asarray([r['category'] for r in rows]),
        panel_indices=np.arange(len(rows)),
        paired_generation_seeds=np.asarray([r['paired_generation_seed'] for r in rows], np.int64))
    manifest = {'arm': args.arm, 'panel_arm': output_name, 'panel': str(PANEL), 'panel_sha256': sha256(PANEL),
        'array': str(path), 'array_sha256': sha256(path), 'checkpoint': str(checkpoint) if checkpoint else None,
        'checkpoint_sha256': sha256(checkpoint) if checkpoint else None,
        'ae_checkpoint': str(AE_PATH), 'ae_sha256': sha256(AE_PATH),
        'decode': 'AE.decode_for_valid_lengths; per-motion valid latent prefix; zero-padded to panel extent',
        'MAR': 18, 'CFG': 4.5, 'temperature': 1.0, 'device': torch.cuda.get_device_name(device),
        'seed_protocol': 'fixed panel paired_generation_seed, reset at each sorted batch'}
    (out_dir/'generation_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'SAVED {path} on {torch.cuda.get_device_name(device)}', flush=True)


if __name__ == '__main__': main()
