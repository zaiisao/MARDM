"""Sample one frozen-posterior contact schedule per recorded panel motion."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from models.foot_contact import ContactModel


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--panel', type=Path, required=True)
    p.add_argument('--posterior', type=Path,
                   default=Path('/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=71000)
    p.add_argument('--device', default='cuda:2')
    a = p.parse_args()
    device = torch.device(a.device)
    torch.cuda.set_device(device)
    with np.load(a.panel, allow_pickle=False) as z:
        world = torch.as_tensor(z['gt_world'], dtype=torch.float32, device=device)
        text = torch.as_tensor(z['text_features'], dtype=torch.float32, device=device)
        lengths = torch.as_tensor(z['lengths'], dtype=torch.long, device=device)
        fixed_geometry = torch.as_tensor(z['geometry'], dtype=torch.float32, device=device)
    batch, frames = world.shape[:2]
    if (batch, frames) != (256, 196):
        raise ValueError(f'expected fixed [256,196] panel, got {batch, frames}')
    model = ContactModel()
    model.load_state_dict(torch.load(a.posterior, map_location='cpu', weights_only=True)['state_dict'], strict=True)
    model.to(device).eval()
    sides = torch.arange(2, device=device).repeat(batch)
    foot_lengths = lengths.repeat_interleave(2)
    ankle = world[:, :, [7, 8]].transpose(1, 2).reshape(batch * 2, frames, 3)
    toe = world[:, :, [10, 11]].transpose(1, 2).reshape(batch * 2, frames, 3)
    foot_text = text.repeat_interleave(2, 0)
    generator = torch.Generator(device=device).manual_seed(a.seed)
    geometry, states = model.sample_posterior(ankle, toe, foot_lengths, sides, foot_text, generator)
    geometry = geometry.reshape(batch, 12)
    states = states.reshape(batch, 2, frames)
    if not torch.allclose(geometry, fixed_geometry, atol=1e-7, rtol=0):
        raise RuntimeError('posterior and deployment geometry disagree')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, states=states.cpu().numpy(), geometry=geometry.cpu().numpy(),
                        lengths=lengths.cpu().numpy())
    print({'motions': batch, 'seed': a.seed, 'posterior': str(a.posterior),
           'posterior_sha256': sha256(a.posterior), 'out': str(a.out)})


if __name__ == '__main__':
    main()
