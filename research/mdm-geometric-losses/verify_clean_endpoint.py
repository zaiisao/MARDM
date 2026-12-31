"""Oracle endpoint check for the linear velocity transport used by MARDM."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from diffusions.transport import path
from diffusions.transport.transport import ModelType, PathType, Transport, WeightType


def check(dtype, atol):
    torch.manual_seed(3407)
    x1 = torch.randn(5, 8, 4, dtype=dtype)
    x0 = torch.randn_like(x1)
    t = torch.tensor([0.0, 0.1, 0.5, 0.9, 0.999], dtype=dtype)
    transport = Transport(
        model_type=ModelType.VELOCITY,
        path_type=PathType.LINEAR,
        loss_type=WeightType.VELOCITY,
        train_eps=0.0,
        sample_eps=0.0,
    )
    transport.sample = lambda target: (t.to(target), x0.to(target), target)

    def oracle_velocity(xt, time, **kwargs):
        time = path.expand_t_like_x(time, xt)
        return (x1.to(xt) - xt) / (1.0 - time)

    terms = transport.training_losses(oracle_velocity, x1)
    error = (terms['pred_clean'] - x1).abs()
    max_error = float(error.max())
    assert max_error <= atol, (dtype, max_error, atol)
    assert float(terms['loss'].max()) <= atol
    return max_error, error.reshape(5, -1).amax(dim=1).tolist()


if __name__ == '__main__':
    for dtype, atol in ((torch.float64, 1e-12), (torch.float32, 2e-6)):
        max_error, per_timestep = check(dtype, atol)
        print(f'{dtype}: max_abs_error={max_error:.3e}; per_timestep={per_timestep}')
