"""Region-factorized categorical coordinates over the existing seven-state heads."""
import torch
from torch.nn import functional as F
from models.foot_contact.prior import ContactMarkovPrior, _sinusoidal_positions

REGION_SIZES=(1,2,4)

def factor_log_probs(raw):
    """Map seven unconstrained coordinates to normalized seven-state log probabilities."""
    if raw.shape[-1]!=7:raise ValueError('expected seven coordinates')
    region=F.log_softmax(raw[...,:3],dim=-1)
    zero=torch.zeros_like(raw[...,:1])
    flat=F.log_softmax(torch.cat((zero,raw[...,3:4]),-1),dim=-1)
    anterior=F.log_softmax(torch.cat((zero,raw[...,4:7]),-1),dim=-1)
    return torch.cat((region[...,:1],region[...,1:2]+flat,region[...,2:3]+anterior),-1)

class FactorPrior(ContactMarkovPrior):
    def forward(self,text,geometry,sides,frames):
        h=self.text_projection(text)+self.geometry_projection(geometry)+self.side_embedding(sides)
        h=h[:,None].expand(-1,frames,-1)
        h=self.encoder(h+_sinusoidal_positions(frames,h.shape[-1],h.device,h.dtype)[None])
        return factor_log_probs(self.init_head(h[:,0])),factor_log_probs(self.edge_head(h[:,1:]).view(len(h),frames-1,7,7))

