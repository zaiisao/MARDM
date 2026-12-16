"""Paired native P0 losses for original/corrected posterior paths."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.AE import AE_models
from models.MARDM import MARDM

DATA = Path('/disk4/jaehoon/HumanML3D')
BASE = '/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar'
P0 = '/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt'
AE = '/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--count', type=int, default=4)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--input', default='audit/results/transition_per_motion.jsonl')
    ap.add_argument('--output', default='audit/results/p0_native_loss_pairs.jsonl')
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('requested CUDA unavailable')
    rows = [json.loads(s) for s in Path(args.input).read_text().splitlines()][:args.count]
    means = torch.tensor(np.load(DATA/'Mean.npy'), device=device, dtype=torch.float32)
    stds = torch.tensor(np.load(DATA/'Std.npy'), device=device, dtype=torch.float32)
    ae = AE_models['AE_Model'](input_width=67)
    ae_state = torch.load(AE, map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_state['ae'], strict=True); ae.to(device).eval().requires_grad_(False)
    MARDM.load_and_freeze_clip = lambda self, version: nn.Identity()
    model = MARDM(ae_dim=512, cond_mode='text', latent_dim=1024, ff_size=4096,
        num_layers=1, num_heads=16, dropout=.2, clip_dim=512, diffmlps_batch_mul=4,
        diffmlps_model='DDPM-XL', cond_drop_prob=.1, contact_conditioning=True,
        contact_attention_heads=8, contact_attention_mode='aligned_local',
        use_kl=False, prediction='xstart')
    base = torch.load(BASE, map_location='cpu', weights_only=False)['ema_mardm']
    current = model.state_dict()
    base_match = {k:v for k,v in base.items() if k in current and current[k].shape == v.shape}
    model.load_state_dict(base_match, strict=False)
    p0 = torch.load(P0, map_location='cpu', weights_only=False)['ema_contact']
    current = model.state_dict()
    delta_match = {k:v for k,v in p0.items() if k in current and current[k].shape == v.shape}
    model.load_state_dict(delta_match, strict=False)

    import clip
    clip_model, _ = clip.load('ViT-B/32', device=str(device), jit=False)
    clip_model.eval().requires_grad_(False)
    def first_caption(clip_id):
        return next(line.split('#')[0].strip() for line in (DATA/'texts'/f'{clip_id}.txt').read_text().splitlines()
                    if line.split('#')[0].strip())
    captions = [first_caption(r['clip_id']) for r in rows]
    with torch.no_grad():
        text = clip_model.encode_text(clip.tokenize(captions, truncate=True).to(device)).float()
    text_by_caption = {c:text[i:i+1] for i,c in enumerate(captions)}
    model.encode_text = lambda texts: torch.cat([text_by_caption[t] for t in texts], 0)
    model.to(device).train()
    ids = {r['clip_id']:r for r in rows}
    output=[]
    for i,row in enumerate(rows):
        raw = torch.tensor(np.load(DATA/'new_joint_vecs'/f"{row['clip_id']}.npy"), device=device, dtype=torch.float32)
        raw = raw[:, :67]
        length = min(len(raw), int(row['frames']), 196)
        length = (length // 4) * 4
        raw = raw[:length]
        motion = ((raw - means) / stds)[None]
        tokens = length // 4
        with torch.no_grad(): latent = ae.encode(motion)
        geometry = torch.tensor(row['geometry_sample'], device=device, dtype=torch.float32).reshape(1,12)
        old_state = torch.tensor(row['old_sampled_states'], device=device, dtype=torch.long)[..., :length]
        new_state = torch.tensor(row['new_sampled_states'], device=device, dtype=torch.long)[..., :length]
        seed = 88000 + i
        torch.manual_seed(seed)
        caption = first_caption(row['clip_id'])
        old_loss = model.forward_loss(latent, [caption], torch.tensor([tokens], device=device),
                                      geometry=geometry, contact_states=old_state)
        torch.manual_seed(seed)
        new_loss = model.forward_loss(latent, [caption], torch.tensor([tokens], device=device),
                                      geometry=geometry, contact_states=new_state)
        output.append({'clip_id':row['clip_id'],'matched_seed':seed,'tokens':tokens,
            'old_native_loss':float(old_loss.detach()),'corrected_native_loss':float(new_loss.detach()),
            'paired_difference_corrected_minus_old':float((new_loss-old_loss).detach()),
            'geometry_identical':True,'mask_timestep_noise_rng_reset':True})
        print(json.dumps(output[-1]),flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(''.join(json.dumps(x)+'\n' for x in output))


if __name__ == '__main__': main()
