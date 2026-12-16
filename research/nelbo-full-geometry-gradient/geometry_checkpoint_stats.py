#!/usr/bin/env python3
"""Measure full q(g|x) marginal variances at saved J3 checkpoints."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path.cwd()))
from train_physmard import motion_feet, P3PosteriorConditioner, Text2MotionDataset


DATA = Path('/disk4/jaehoon/HumanML3D')
RUN = Path('/disk4/jaehoon/physmard_full_geometry_gradient_20261217/J3')
P3 = Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
P3_CONFIG = Path('configs/physmard_p3_scheme2_adaptation.json')
SEED = 2026121601


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    mean_np = np.load(DATA / 'Mean.npy').astype(np.float32)
    std_np = np.load(DATA / 'Std.npy').astype(np.float32)
    dataset = Text2MotionDataset(mean_np, std_np, str(DATA / 'train.txt'), 't2m',
        str(DATA / 'new_joint_vecs'), str(DATA / 'texts'), 4, 196, 20, evaluation=False)
    loader = DataLoader(dataset, batch_size=4, shuffle=True, drop_last=True,
        num_workers=0, generator=torch.Generator().manual_seed(SEED))
    _, motion, lengths = next(iter(loader))
    mean, std = torch.from_numpy(mean_np), torch.from_numpy(std_np)
    ankle, toe = motion_feet(motion.float(), lengths.long(), mean, std)
    batch = len(lengths)
    sides = torch.arange(2).repeat(batch)
    flat_lengths = lengths[:, None].expand(-1, 2).reshape(-1)
    conditioner = P3PosteriorConditioner(str(P3), str(P3_CONFIG), 'cpu')
    posterior = conditioner.posterior.eval()
    records = {}
    with torch.no_grad():
        for step in (0, 100, 300, 1000):
            checkpoint = torch.load(RUN / f'checkpoint_{step:06d}.pt',
                                    map_location='cpu', weights_only=False)
            posterior.load_state_dict(checkpoint['posterior'], strict=True)
            del checkpoint
            q_mean, q_chol = posterior.geometry_encoder(
                ankle, toe, flat_lengths, sides)
            covariance = q_chol @ q_chol.transpose(-1, -2)
            marginal_variance = covariance.diagonal(dim1=-2, dim2=-1)
            records[str(step)] = {
                'posterior_mean_by_dimension': q_mean.mean(dim=0).tolist(),
                'marginal_variance_by_dimension': marginal_variance.mean(dim=0).tolist(),
                'marginal_variance_min': float(marginal_variance.min()),
                'marginal_variance_max': float(marginal_variance.max()),
                'sample_count': int(q_mean.shape[0]),
            }
    output = Path('research/nelbo-full-geometry-gradient/results/geometry_checkpoint_stats.json')
    output.write_text(json.dumps({
        'purpose': 'Full marginal covariance diagonal on a fixed, seeded 4-motion train batch; descriptive checkpoint diagnostic, not the per-step training batch.',
        'seed': SEED, 'steps': records,
    }, indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    main()
