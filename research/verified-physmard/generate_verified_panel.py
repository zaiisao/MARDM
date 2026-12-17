#!/usr/bin/env python3
"""Generate fixed-panel ordinary text samples with the verified pipeline."""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.geometry import load_support_geometry
from models.foot_contact.inference import sample_text_geometry_and_states
from models.foot_contact.posterior import ManuscriptContactPosterior
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from train_physmard import load_generator

PANEL = ROOT / 'research/historical-physical-evaluation/dev_panel_256.json'
PANEL_ARRAYS = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated')
DATA = Path('/disk4/jaehoon/HumanML3D')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
BASE = Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=('Corrected_P0_EMA','Corrected_J3_EMA','Verified_P0_EMA', 'Verified_J3_EMA'), required=True)
    parser.add_argument('--p0-checkpoint', required=True)
    parser.add_argument('--p3-checkpoint', required=True)
    parser.add_argument('--p3-config', required=True)
    parser.add_argument('--j3-checkpoint')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--output-dir', default='/disk4/jaehoon/physmard_verified_20261217/generated')
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError(f'CUDA unavailable in requested environment/device: {device}')
    torch.cuda.set_device(device)
    rows = json.loads(PANEL.read_text())['items']
    eval_mean = np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
    eval_std = np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    train_mean = torch.as_tensor(np.load(DATA/'Mean.npy').astype(np.float32), device=device)
    train_std = torch.as_tensor(np.load(DATA/'Std.npy').astype(np.float32), device=device)
    ae = AE_models['AE_Model'](input_width=67).to(device).eval()
    ae_blob = torch.load(AE_PATH, map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_blob['ae'], strict=True)
    ae.requires_grad_(False)
    del ae_blob

    model = physmard_manuscript(ae_dim=512, cond_mode='text', prediction='xstart',
        use_kl=False, contact_conditioning=True, contact_attention_mode='aligned_local').to(device)
    load_generator(model, BASE, Path(args.p0_checkpoint))
    if args.arm.endswith('P0_EMA'):
        posterior = P3PosteriorConditioner(args.p3_checkpoint, args.p3_config, device).posterior
    else:
        if not args.j3_checkpoint:
            raise ValueError('--j3-checkpoint is required for J3 generation')
        saved = torch.load(args.j3_checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['ema_contact'], strict=False)
        ps = saved['posterior']
        anatomy = load_support_geometry()
        sides = ('left', 'right')
        posterior = ManuscriptContactPosterior(
            ps['geometry_encoder.feature_mean'], ps['geometry_encoder.feature_sd'],
            torch.tensor([anatomy[s]['mean'] for s in sides]),
            torch.tensor([anatomy[s]['covariance'] for s in sides]))
        posterior.load_state_dict(ps, strict=True)
        del saved
    posterior.to(device).eval().requires_grad_(False)

    class TextPrior:
        @torch.no_grad()
        def __call__(self, text, latent_lengths, padded_frames):
            lengths = torch.as_tensor(latent_lengths, device=device, dtype=torch.long) * 4
            return sample_text_geometry_and_states(posterior, posterior.contact_prior,
                text, lengths, padded_frames)

    model.eval().requires_grad_(False)
    output = np.zeros((len(rows), 196, 67), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start+args.batch_size]
            ordered = sorted(batch, key=lambda r: len(r['tokens']) + 2, reverse=True)
            panel_indices = np.asarray([r['panel_index'] for r in ordered], dtype=np.int64)
            lengths = torch.as_tensor([r['frames'] for r in ordered], device=device)
            seed_all(int(ordered[0]['paired_generation_seed']))
            latent = model.generate([r['caption'] for r in ordered], lengths // 4,
                timesteps=18, cond_scale=4.5, temperature=1.0,
                contact_sampler=TextPrior())
            decoded = model.decoder_time_major(ae.decode_for_valid_lengths(latent, lengths // 4)).float()
            eval_norm = (decoded * train_std[None, None] + train_mean[None, None]
                         - torch.as_tensor(eval_mean, device=device)[None, None]) / torch.as_tensor(eval_std, device=device)[None, None]
            decoded_eval = eval_norm.cpu().numpy()
            arr = np.zeros((len(ordered), 196, 67), dtype=np.float32)
            arr[:, :decoded_eval.shape[1], :decoded_eval.shape[2]] = decoded_eval
            for row_i, panel_i in enumerate(panel_indices):
                arr[row_i, int(ordered[row_i]['frames']):] = 0.0
                output[panel_i] = arr[row_i]
            print(f'{args.arm}: {start + len(batch)}/{len(rows)}', flush=True)
    out = Path(args.output_dir) / args.arm
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'generated_dev_panel_256.npz'
    np.savez_compressed(path, normalized_motions=output,
        lengths=np.asarray([r['frames'] for r in rows], np.int32),
        captions=np.asarray([r['caption'] for r in rows]),
        motion_ids=np.asarray([r['motion_id'] for r in rows]),
        categories=np.asarray([r['category'] for r in rows]),
        panel_indices=np.arange(len(rows)),
        paired_generation_seeds=np.asarray([r['paired_generation_seed'] for r in rows], np.int64))
    manifest = {
        'arm': args.arm, 'panel': str(PANEL), 'panel_sha256': sha256(PANEL),
        'generated_array': str(path), 'generated_array_sha256': sha256(path),
        'generator_checkpoint': str(args.p0_checkpoint),
        'generator_checkpoint_sha256': sha256(args.p0_checkpoint),
        'initializer': str(BASE), 'initializer_sha256': sha256(BASE),
        'autoencoder': str(AE_PATH), 'autoencoder_sha256': sha256(AE_PATH),
        'corrected_p3_checkpoint': str(args.p3_checkpoint),
        'corrected_p3_checkpoint_sha256': sha256(args.p3_checkpoint),
        'corrected_p3_config': str(args.p3_config),
        'corrected_p3_config_sha256': sha256(args.p3_config),
        'j3_checkpoint': args.j3_checkpoint,
        'j3_checkpoint_sha256': sha256(args.j3_checkpoint) if args.j3_checkpoint else None,
        'conditions': 'ordinary text-conditioned geometry and contact prior sampling',
        'MAR': 18, 'CFG': 4.5, 'temperature': 1.0,
        'device': torch.cuda.get_device_name(device), 'seed_source': 'paired_generation_seed from fixed panel',
    }
    path.with_name('generation_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'SAVED {path} on {torch.cuda.get_device_name(device)}', flush=True)


if __name__ == '__main__':
    main()
