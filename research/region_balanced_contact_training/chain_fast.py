"""Exact parallel forward/backward messages using the existing log-semiring scan."""
import torch
from models.foot_contact.chain import log_prefix_scan

def marginals(init,frame,edge,lengths):
    b,t,k=frame.shape
    if t==1:return (init+frame[:,0]).softmax(-1)[:,None],frame.new_zeros((b,0,k,k))
    eye=frame.new_full((k,k),-1e9);eye.fill_diagonal_(0)
    valid=torch.arange(1,t,device=frame.device)[None]<lengths[:,None]
    mats=torch.where(valid[...,None,None],edge+frame[:,1:,None,:],eye)
    prefix=log_prefix_scan(mats)
    a0=init+frame[:,0]
    alpha=torch.cat((a0[:,None],torch.logsumexp(a0[:,None,:,None]+prefix,dim=-2)),dim=1)
    suffix=log_prefix_scan(mats.flip(1).transpose(-1,-2)).flip(1).transpose(-1,-2)
    beta=torch.cat((torch.logsumexp(suffix,dim=-1),frame.new_zeros((b,1,k))),dim=1)
    z=torch.logsumexp(alpha[:,-1],dim=-1)
    gamma=(alpha+beta-z[:,None,None]).exp()
    xi=(alpha[:,:-1,:,None]+edge+frame[:,1:,None,:]+beta[:,1:,None,:]-z[:,None,None,None]).exp()
    return gamma,torch.where(valid[...,None,None],xi,torch.zeros_like(xi))
