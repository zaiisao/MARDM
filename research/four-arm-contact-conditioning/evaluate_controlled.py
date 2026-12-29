"""Replay Stage 6 localized contact interventions for one arm/checkpoint."""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
from utils.motion_process import recover_from_ric


PANEL = Path('/disk2/janine/mardm_historical_optimizer_recovery_2k/controlled_localized_2000_32.npz')
SEEDS = (2026121501, 2026121502)


def generate(arm, step, device):
    panel_sha = run.sha256(PANEL)
    if panel_sha != '8a0483ae0b16ae8f07725e218181108bf726e9766e8c2c41729baecac9bd9b73':
        raise RuntimeError('Stage 6 panel hash mismatch')
    panel = np.load(PANEL, allow_pickle=False)
    model, ae, _, _ = run.load_runtime(arm, device)
    checkpoint_path = run.OUTPUT / f'arm_{arm}' / f'checkpoint_{step:04d}.pt'
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if int(saved['step']) != step:
        raise RuntimeError('checkpoint step mismatch')
    model.load_state_dict(saved['trainable'], strict=False)
    model.eval()
    mean = torch.as_tensor(np.load(run.DATA / 'Mean.npy'), device=device, dtype=torch.float32)
    std = torch.as_tensor(np.load(run.DATA / 'Std.npy'), device=device, dtype=torch.float32)
    captions = panel['captions'].tolist()
    lengths = torch.as_tensor(panel['lengths'] // ae.temporal_stride, device=device, dtype=torch.long)
    geometry = torch.as_tensor(panel['geometry'], device=device, dtype=torch.float32)
    variants = {
        'original': torch.as_tensor(panel['original_states'], device=device, dtype=torch.long),
        'localized': torch.as_tensor(panel['localized_states'], device=device, dtype=torch.long),
    }
    worlds = {}
    for seed in SEEDS:
        for condition, states in variants.items():
            run.seed_all(seed)
            with torch.no_grad():
                latents = model.generate(
                    captions, lengths, timesteps=18, cond_scale=1.0, geometry=geometry,
                    contact_states=states, temperature=1.0,
                )
                normalized_motion = ae.decode(latents)
                world = recover_from_ric(normalized_motion * std + mean, 22)
            worlds[f'{condition}_{seed}'] = world.detach().cpu().numpy().astype(np.float32)
            print(f'arm={arm} step={step} seed={seed} condition={condition}', flush=True)
    output_dir = run.OUTPUT / 'results' / f'step_{step:04d}'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'arm_{arm}_world.npz'
    np.savez_compressed(output_path, **worlds)
    manifest = {
        'arm': arm, 'step': step, 'checkpoint': str(checkpoint_path),
        'checkpoint_sha256': run.sha256(checkpoint_path), 'panel': str(PANEL),
        'panel_sha256': panel_sha, 'seeds': list(SEEDS), 'cfg': 1.0,
        'mar_iterations': 18, 'token_diffusion_steps': 50, 'temperature': 1.0,
        'world_arrays': str(output_path), 'world_arrays_sha256': run.sha256(output_path),
        'device': torch.cuda.get_device_name(device),
    }
    (output_dir / f'arm_{arm}_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return output_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=('A', 'B', 'C', 'D'), required=True)
    parser.add_argument('--step', type=int, required=True)
    args = parser.parse_args()
    device = torch.device('cuda:0')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    generate(args.arm, args.step, device)
