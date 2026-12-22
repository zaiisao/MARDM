"""Frozen lag-covariance Gaussian for contiguous sticking transitions."""
import math
from functools import lru_cache
import numpy as np
import torch
from models.correlated_sticking import episode_groups, decoded_velocity
from models.MARDM import MARDM
from models.canonical_objective import generation_regularizers


def lag_matrix(lags,n):
    """Position covariance [time,axis,time,axis], lag[k]=Cov(e_t,e_{t+k})."""
    if n>len(lags):raise ValueError('episode exceeds calibrated covariance support')
    i=np.arange(n); delta=i[None,:]-i[:,None]
    blocks=lags[np.abs(delta)].copy()
    blocks[delta<0]=blocks[delta<0].transpose(0,2,1)
    return blocks.transpose(0,2,1,3).reshape(2*n,2*n)


class EmpiricalSticking:
    def __init__(self,lags,position_covariances=None):
        self.position_covariances=position_covariances
        self.lags=np.asarray(lags,dtype=np.float64)
        if self.lags.ndim!=3 or self.lags.shape[1:]!=(2,2) or not np.isfinite(self.lags).all():
            raise ValueError('expected finite lag covariance [L,2,2]')
        self._cache={}

    def factor(self,n,ss,device):
        key=(n,float(ss),str(device))
        if key not in self._cache:
            p0=(self.position_covariances[n] if self.position_covariances is not None
                else lag_matrix(self.lags,n+1))
            p=torch.as_tensor(p0,device=device,dtype=torch.float64)
            d=torch.zeros(n,n+1,device=device,dtype=torch.float64)
            k=torch.arange(n,device=device)
            d[k,k]=-20.;d[k,k+1]=20.
            d=torch.kron(d,torch.eye(2,device=device,dtype=torch.float64))
            cov=float(ss)**2*torch.eye(2*n,device=device,dtype=torch.float64)+d@p@d.T
            self._cache[key]=torch.linalg.cholesky((cov+cov.T)*.5)
        return self._cache[key]

    def __call__(self,velocity,stick,sigma_stick,full_normalizer=False):
        ss=float(sigma_stick)
        if not math.isfinite(ss) or ss<=0:raise ValueError('invalid sticking scale')
        b,feet,t,c=velocity.shape
        if c!=2 or stick.shape!=(b,feet,t):raise ValueError('invalid velocity layout')
        result=velocity.sum()*0
        for n,entries in episode_groups(stick).items():
            ix=torch.tensor(entries,device=velocity.device,dtype=torch.long)
            times=ix[:,2,None]+torch.arange(n,device=velocity.device)
            v=velocity[ix[:,0,None],ix[:,1,None],times].double().reshape(-1,2*n)
            chol=self.factor(n,ss,velocity.device)
            white=torch.linalg.solve_triangular(chol,v.T,upper=False)
            nll=.5*white.square().sum()+len(entries)*torch.diagonal(chol).log().sum()
            # Historical loss omits the independent Gaussian normalizer.
            # The constant offset restores exact zero-covariance parity.
            offset=n*math.log(ss**2)
            if not full_normalizer:nll=nll-len(entries)*offset
            else:nll=nll+len(entries)*n*math.log(2*math.pi)
            result=result+nll.to(velocity.dtype)/b
        return result


def empirical_derived_nll(model,latents,captions,lengths,geometry,states,*,decoder,mean,std,scales,covariance):
    native,predictions,mask,valid,diffusion=MARDM.forward_loss(model,latents,captions,lengths,
        geometry=geometry,contact_states=states,return_prediction=True,return_vlb=True)
    rows=[]
    for p in predictions.unbind(0):
        dec=model.decoder_time_major(decoder(p))
        kw=dict(lengths=lengths*4,mean=mean,std=std,geometry=geometry.detach(),states=states)
        terms=generation_regularizers(dec,**kw,scales=scales,sequence_sums=True)
        v,stick=decoded_velocity(dec,**kw)
        terms={k:.5*x for k,x in terms.items() if k!='velocity'}
        terms['velocity']=covariance(v,stick,scales['stick_speed_sd'],full_normalizer=True)
        rows.append(terms)
    terms={k:torch.stack([r[k] for r in rows]).mean() for k in rows[0]}
    physical=sum(terms.values())
    return diffusion+physical,dict(reconstruction=diffusion,native_mse=native,physical=physical,
        predicted_replicas=predictions,mask=mask,valid=valid,**terms)


def load_covariance(path):
    with np.load(path) as z:
        lags=z['lag_covariance']
        matrices={n:z[str(n)] for n in range(1,len(lags))}
    return EmpiricalSticking(lags,matrices)
