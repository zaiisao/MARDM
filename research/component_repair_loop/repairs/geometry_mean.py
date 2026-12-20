"""A frozen-covariance, ridge-fitted residual mean adapter for the geometry prior.

The feature map is normalized frozen CLIP text plus an intercept. The target is
the frozen posterior minus the original prior mean in anatomical Cholesky units.
No posterior, contact, or generator parameters are changed.
"""
import torch
import torch.nn.functional as F

def features(text):
 return torch.cat((F.normalize(text.float(),dim=-1),torch.ones_like(text[...,:1]).float()),-1)

def corrected_mean(text,sides,base_mean,weights):
 return base_mean+torch.einsum('bi,bij->bj',features(text),weights[sides])
