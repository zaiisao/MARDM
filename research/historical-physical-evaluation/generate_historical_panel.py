#!/usr/bin/env python3
"""Generate missing matched validation-panel arrays; checkpoint files stay external."""
import argparse, json, os, random, sys
from pathlib import Path

import numpy as np
import torch

SRC = Path('/tmp/physmard_validation_source_20261203')
PANEL = Path(__file__).with_name('dev_panel_256.json')
OUT = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated')
DATA = Path('/disk4/jaehoon/HumanML3D')
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
ORIGINAL = Path('/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar')
BASE = Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')
P0 = Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt')
J3 = Path('/disk4/jaehoon/physmard_full_geometry_gradient_20261217/J3/checkpoint_001000.pt')
PIDM_J3 = Path('/disk4/jaehoon/physmard_pidm_penetration_20261217/J3/checkpoint_001000.pt')


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=('AE_reconstruction', 'Original_released', 'Current_J3_EMA', 'PIDM_J3_EMA'), required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--pidm-checkpoint', default=str(PIDM_J3))
    ap.add_argument('--output-root', default=str(OUT))
    a = ap.parse_args()
    device = torch.device(a.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError(f'CUDA unavailable in requested environment/device: {a.device}')
    torch.cuda.set_device(device)
    root = Path(__file__).resolve().parents[2]
    if a.arm in ('Current_J3_EMA', 'PIDM_J3_EMA'):
        os.chdir(root); sys.path.insert(0, str(root))
    else:
        os.chdir(SRC); sys.path.insert(0, str(SRC))
    rows = json.loads(PANEL.read_text())['items']
    # The historical saved 48k initializer array is reused by a separate audit script.
    eval_mean = np.load(SRC/'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
    eval_std = np.load(SRC/'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    train_mean = torch.as_tensor(np.load(DATA/'Mean.npy').astype(np.float32), device=device)
    train_std = torch.as_tensor(np.load(DATA/'Std.npy').astype(np.float32), device=device)
    refs = np.load(OUT/'validation_reference_panel_256.npz', allow_pickle=False)['normalized_motions'].astype(np.float32)
    ae_blob = torch.load(AE_PATH, map_location='cpu', weights_only=False)
    from models.AE import AE_models
    ae = AE_models['AE_Model'](input_width=67).to(device).eval()
    ae.load_state_dict(ae_blob['ae'], strict=True)
    del ae_blob
    model = None
    if a.arm == 'Original_released':
        from models.MARDM import MARDM_models
        blob = torch.load(ORIGINAL, map_location='cpu', weights_only=False)
        model = MARDM_models['MARDM-DDPM-XL'](ae_dim=512, cond_mode='text', prediction='epsilon').to(device).eval()
        missing, unexpected = model.load_state_dict(blob['ema_mardm'], strict=False)
        if unexpected or any(not k.startswith('clip_model.') for k in missing):
            raise RuntimeError(f'original checkpoint mismatch: missing={missing}, unexpected={unexpected}')
        del blob
    elif a.arm in ('Current_J3_EMA', 'PIDM_J3_EMA'):
        # Use the exact active PhysMARD implementation and its trained text-conditioned
        # geometry/contact prior. No motion encoder, recorded motion, or scripted plan is used.
        sys.path.insert(0, str(root))
        from models.PhysMARD import physmard_manuscript
        from train_physmard import load_generator
        from models.foot_contact.posterior import ManuscriptContactPosterior
        from models.foot_contact.geometry import load_support_geometry
        from models.foot_contact.inference import sample_text_geometry_and_states
        model = physmard_manuscript(ae_dim=512, cond_mode='text', prediction='xstart',
            use_kl=False, contact_conditioning=True, contact_attention_mode='aligned_local').to(device)
        load_generator(model, BASE, P0)
        checkpoint = J3 if a.arm == 'Current_J3_EMA' else Path(a.pidm_checkpoint)
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(state['ema_contact'], strict=False)
        ps = state['posterior']
        anatomy = load_support_geometry()
        sides = ('left', 'right')
        posterior = ManuscriptContactPosterior(
            ps['geometry_encoder.feature_mean'], ps['geometry_encoder.feature_sd'],
            torch.tensor([anatomy[s]['mean'] for s in sides]),
            torch.tensor([anatomy[s]['covariance'] for s in sides]))
        posterior.load_state_dict(ps, strict=True)
        posterior.to(device).eval().requires_grad_(False)
        class TextPriorSampler:
            @torch.no_grad()
            def __call__(self, text_embedding, latent_lengths, padded_frames):
                frame_lengths = torch.as_tensor(latent_lengths, device=device, dtype=torch.long)*4
                return sample_text_geometry_and_states(posterior, posterior.contact_prior,
                    text_embedding, frame_lengths, padded_frames)
        model = model.to(device).eval()
        model._evaluation_text_prior = TextPriorSampler()
        del state
    output = np.zeros((len(rows), 196, 67), dtype=np.float32)
    with torch.inference_mode():
      for start in range(0, len(rows), a.batch_size):
        batch = rows[start:start+a.batch_size]
        ordered = sorted(batch, key=lambda r: len(r['tokens'])+2, reverse=True)
        ix = np.asarray([r['panel_index'] for r in ordered], dtype=np.int64)
        lengths = torch.as_tensor([r['frames'] for r in ordered], device=device)
        seed = int(ordered[0]['paired_generation_seed'])
        seed_all(seed)
        if a.arm == 'AE_reconstruction':
            real = torch.as_tensor(refs[ix], device=device)
            physical = real*torch.as_tensor(eval_std,device=device)+torch.as_tensor(eval_mean,device=device)
            normalized = (physical-train_mean[None,None])/train_std[None,None]
            latent = ae.encode(normalized)
            decoded = ae.decode(latent)
        elif a.arm == 'Original_released':
            latent = model.generate([r['caption'] for r in ordered], lengths//4,
                timesteps=18, cond_scale=4.5, temperature=1.0)
            decoded = ae.decode(latent)
        else:
            latent = model.generate([r['caption'] for r in ordered], lengths//4,
                timesteps=18, cond_scale=4.5, temperature=1.0,
                contact_sampler=model._evaluation_text_prior)
            decoded = model.decoder_time_major(ae.decode(latent))
        decoded = decoded.float()
        eval_norm = (decoded*train_std[None,None]+train_mean[None,None]
                     - torch.as_tensor(eval_mean,device=device)[None,None]) / torch.as_tensor(eval_std,device=device)[None,None]
        arr = eval_norm.detach().cpu().numpy()
        for row_i, panel_i in enumerate(ix): output[panel_i,:arr.shape[1]] = arr[row_i,:196,:67]
        print(f'{a.arm}: {start+len(batch)}/{len(rows)}', flush=True)
    outdir=Path(a.output_root)/a.arm; outdir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(outdir/'generated_dev_panel_256.npz', normalized_motions=output,
        lengths=np.asarray([r['frames'] for r in rows],np.int32),
        captions=np.asarray([r['caption'] for r in rows]), motion_ids=np.asarray([r['motion_id'] for r in rows]),
        categories=np.asarray([r['category'] for r in rows]), panel_indices=np.arange(len(rows)),
        paired_generation_seeds=np.asarray([r['paired_generation_seed'] for r in rows],np.int64))
    print(f'SAVED {outdir}/generated_dev_panel_256.npz on {torch.cuda.get_device_name(device)}')

if __name__ == '__main__': main()
