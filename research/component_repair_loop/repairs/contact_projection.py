"""Minimum-KL chain projection onto calibrated binary loading marginals."""
import torch
from models.foot_contact.chain import chain_log_partition_forward,chain_marginals

@torch.no_grad()
def project_loading(init,frame,edge,lengths,prob,steps=40):
    # Reweight complete paths by exp(sum_t lambda_t * I[state_t != 0]).
    # The resulting chain is normalized by its exact partition function.
    f=frame.double();e=edge.double();i=init.double();p=prob.double().clamp(1e-5,1-1e-5)
    valid=torch.arange(f.shape[1],device=f.device)[None]<lengths[:,None]
    indicator=(torch.arange(7,device=f.device)>0).double()
    lam=torch.zeros_like(p,requires_grad=True)
    opt=torch.optim.LBFGS([lam],max_iter=steps,line_search_fn='strong_wolfe',
                          tolerance_grad=1e-7,tolerance_change=1e-10)
    def closure():
        opt.zero_grad()
        shifted=f+lam[...,None]*indicator*valid[...,None]
        z=chain_log_partition_forward(i,shifted,e,lengths)
        gamma,_=chain_marginals(i,shifted,e,lengths)
        marginal=gamma[...,1:].sum(-1)
        lam.grad=(marginal-p)*valid
        return (z.sum()-(lam*p*valid).sum()).detach()
    opt.step(closure)
    shifted=f+lam.detach()[...,None]*indicator*valid[...,None]
    gamma,_=chain_marginals(i,shifted,e,lengths)
    error=((gamma[...,1:].sum(-1)-p).abs()*valid).max()
    return shifted.to(frame.dtype),gamma.to(frame.dtype),float(error)
