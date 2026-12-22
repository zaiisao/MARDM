"""Frozen text/contact generation followed by bounded terminal latent correction."""
import torch
from .correction import correct,decode

def generate(s,text,lengths,geometry,states,seed):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    priorities=torch.rand(len(text),int(lengths.max())//4,device=text.device)
    with torch.no_grad():
        return s.m.generate(text,lengths//4,18,1.,geometry=geometry,
            contact_states=states,initial_priorities=priorities).detach()

def refine(s,latent,geometry,states):
    return correct(s,latent,geometry,states)
