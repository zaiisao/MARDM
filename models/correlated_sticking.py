"""Episode Gaussian sticking NLL with frozen positional uncertainty."""
import math
from functools import lru_cache
import numpy as np
import torch
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices, classify_contact_transitions, STICK
from utils.motion_process import recover_from_ric

@lru_cache(maxsize=256)
def factor(n, sigma_stick, sigma_position, device):
    # D D^T for n consecutive differences of n+1 position observations.
    eye=torch.eye(n,device=device,dtype=torch.float64)
    cov=eye*(sigma_stick**2+2*sigma_position**2/.05**2)
    if n>1:
        off=torch.ones(n-1,device=device,dtype=torch.float64)*(-sigma_position**2/.05**2)
        cov=cov+torch.diag(off,1)+torch.diag(off,-1)
    return torch.linalg.cholesky(cov)

def episode_groups(stick):
    """Groups of (batch, foot, first transition) by contiguous edge count."""
    a=stick.detach().cpu().numpy().astype(np.int8)
    groups={}
    for b in range(a.shape[0]):
        for f in range(a.shape[1]):
            diff=np.diff(np.pad(a[b,f],(1,1)))
            starts=np.flatnonzero(diff==1);ends=np.flatnonzero(diff==-1)
            for start,end in zip(starts,ends):
                groups.setdefault(int(end-start),[]).append((b,f,int(start)))
    return groups

def sticking_nll(velocity, stick, sigma_stick, sigma_position):
    """Sum independent episode NLLs, mean over sequences.

    Subtract the fixed independent-Gaussian normalizer so sigma_position=0
    exactly matches the historical half squared standardized residual. This
    constant has no gradient to the generator or the frozen scales.
    """
    ss=float(sigma_stick);sp=float(sigma_position)
    if not math.isfinite(ss) or ss<=0 or not math.isfinite(sp) or sp<0:
        raise ValueError('invalid frozen position or velocity scale')
    b,feet,t,c=velocity.shape
    if c!=2 or stick.shape!=(b,feet,t):raise ValueError('invalid velocity layout')
    result=velocity.sum()*0
    for n,entries in episode_groups(stick).items():
        ix=torch.tensor(entries,device=velocity.device,dtype=torch.long)
        times=ix[:,2,None]+torch.arange(n,device=velocity.device)
        v=velocity[ix[:,0,None],ix[:,1,None],times].double() # [episodes,n,2]
        chol=factor(n,ss,sp,str(velocity.device))
        whitened=torch.linalg.solve_triangular(chol,v,upper=False)
        # Full normalizer for both axes, minus the original fixed normalizer.
        logdet=2*torch.diagonal(chol).log().sum()
        nll=.5*whitened.square().sum()+len(entries)*(logdet-n*math.log(ss**2))
        result=result+nll.to(velocity.dtype)/b
    return result

def decoded_velocity(decoded, *, lengths, mean, std, geometry, states):
    b,frames,_=decoded.shape;device=decoded.device
    valid=(torch.arange(frames,device=device)[None,None]<lengths[:,None,None]).expand(b,2,frames)
    states=states[...,:frames]
    joints=recover_from_ric(decoded.float()*std+mean,22)
    ankle=joints[:,:,[7,8]].transpose(1,2)
    toe=joints[:,:,[10,11]].transpose(1,2)
    ankle=torch.where(valid[...,None],ankle,torch.zeros_like(ankle))
    unit=torch.zeros_like(ankle);unit[...,0]=1
    toe=torch.where(valid[...,None],toe,ankle+unit)
    pts=support_point_positions(ankle.reshape(b*2,frames,3),toe.reshape(b*2,frames,3),
                                geometry.detach().reshape(b*2,6)).reshape(b,2,frames,3,3)
    dest=support_indices(states[...,1:])[...,None,None].expand(-1,-1,-1,1,3)
    v=(pts[:,:,1:].gather(3,dest)-pts[:,:,:-1].gather(3,dest)).squeeze(3)[...,[0,2]]/.05
    stick=(classify_contact_transitions(states[...,:-1],states[...,1:])==STICK)&valid[...,1:]&valid[...,:-1]
    return v,stick

def correlated_derived_nll(model, latents, captions, lengths, geometry, states, *,
                           decoder, mean, std, scales, sigma_position):
    from models.MARDM import MARDM
    from models.canonical_objective import generation_regularizers
    native,predictions,mask,valid,diffusion=MARDM.forward_loss(model,latents,captions,lengths,
        geometry=geometry,contact_states=states,return_prediction=True,return_vlb=True)
    rows=[]
    for p in predictions.unbind(0):
        dec=model.decoder_time_major(decoder(p))
        kw=dict(lengths=lengths*4,mean=mean,std=std,geometry=geometry.detach(),states=states)
        terms=generation_regularizers(dec,**kw,scales=scales,sequence_sums=True)
        v,stick=decoded_velocity(dec,**kw)
        terms={k:.5*x for k,x in terms.items() if k!='velocity'}
        terms['velocity']=sticking_nll(v,stick,scales['stick_speed_sd'],sigma_position)
        rows.append(terms)
    terms={k:torch.stack([r[k] for r in rows]).mean() for k in rows[0]}
    physical=sum(terms.values())
    return diffusion+physical,dict(reconstruction=diffusion,native_mse=native,
        physical=physical,predicted_replicas=predictions,mask=mask,valid=valid,**terms)
