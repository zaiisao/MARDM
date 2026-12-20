"""Optional binary loading readout. It does not alter contact-chain inference."""
import torch
from torch import nn

class LoadingReadout(nn.Module):
    def __init__(self, mean, scale, coef, intercept):
        super().__init__()
        for name, value in [('mean', mean), ('scale', scale), ('coef', coef), ('intercept', intercept)]:
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float64))
        if self.mean.shape != (3,) or self.scale.shape != (3,) or self.coef.shape != (3,):
            raise ValueError('Expected three calibrated evidence features')
        if not (self.scale > 0).all():
            raise ValueError('Feature scales must be positive')

    def forward(self, full_logodds, prior_logodds, frame_log_evidence):
        x = torch.stack((full_logodds, prior_logodds, frame_log_evidence), dim=-1).double().clamp(-20, 20)
        return torch.sigmoid(((x - self.mean) / self.scale) @ self.coef + self.intercept)
