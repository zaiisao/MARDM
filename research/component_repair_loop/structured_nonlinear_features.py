"""Fixed nonlinear expansion of the structured readout features."""
import torch

def expand(f, model):
    a=(f-model['base_mu'])/model['base_sd']
    return torch.cat((f,torch.relu(a@model['projection'])),dim=-1)
