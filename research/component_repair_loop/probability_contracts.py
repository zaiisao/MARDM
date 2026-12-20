"""Independent numerical contracts for the production probability kernels."""
import itertools, json, math
from pathlib import Path
import torch
from models.foot_contact.chain import (chain_log_partition, chain_log_partition_forward, exact_edge_marginals, ffbs_sample)
from models.foot_contact.likelihood import PhysicalObservationLikelihood
from models.foot_contact.geometry import load_support_geometry
from models.nelbo import continuous_token_vlb, reduce_sequence_vlb
from torch.distributions import Normal, MultivariateNormal, kl_divergence

def err(a,b):
 return float((a-b).abs().max())

def chain():
 torch.manual_seed(241);d=torch.float64;b,t,k=2,4,3
 ini=torch.randn(b,k,dtype=d,requires_grad=True);fr=torch.randn(b,t,k,dtype=d,requires_grad=True)
 ed=torch.randn(b,t-1,k,k,dtype=d,requires_grad=True);length=torch.tensor([4,2]);zs=[];gs=[];xs=[]
 for j,n in enumerate(length.tolist()):
  paths=list(itertools.product(range(k),repeat=n))
  scores=torch.stack([ini[j,p[0]]+sum(fr[j,i,p[i]] for i in range(n))+sum(ed[j,i,p[i],p[i+1]] for i in range(n-1)) for p in paths])
  zs.append(torch.logsumexp(scores,0));probs=scores.detach().softmax(0)
  g=torch.zeros(t,k,dtype=d);x=torch.zeros(t-1,k,k,dtype=d)
  for p,w in zip(paths,probs):
   for i,s in enumerate(p):g[i,s]+=w
   for i in range(n-1):x[i,p[i],p[i+1]]+=w
  gs.append(g);xs.append(x)
 z=chain_log_partition(ini,fr,ed,length);g,x=exact_edge_marginals(ini,fr,ed,length)
 grad=torch.autograd.grad(z.sum(),(ini,fr,ed));gm=torch.stack(gs);xm=torch.stack(xs)
 valid=torch.arange(t)[None]<length[:,None]
 samples=ffbs_sample(ini[:1].detach(),fr[:1].detach(),ed[:1].detach(),length[:1],2000,torch.Generator().manual_seed(42))[:,0]
 freq=torch.nn.functional.one_hot(samples,k).double().mean(0)
 out=dict(partition=err(z,torch.stack(zs)),sequential=err(z,chain_log_partition_forward(ini,fr,ed,length)),node=err(g[valid],gm[valid]),edge=err(x,xm),gradient=max(err(grad[0],gm[:,0]),err(grad[1],gm),err(grad[2],xm)),ffbs_max_error=err(freq,gm[0]))
 assert max(v for k,v in out.items() if k!='ffbs_max_error')<1e-10 and out['ffbs_max_error']<.06,out
 return out

def physical():
 torch.manual_seed(8);d=torch.float64;mod=PhysicalObservationLikelihood().double()
 b,t=2,5;ank=torch.randn(b,t,3,dtype=d)*.03;ank[...,1]+=.08;ank.requires_grad_()
 direction=torch.randn(b,t,3,dtype=d)*.03;direction[...,0]+=.23;toe=(ank+direction).detach().requires_grad_()
 geom=torch.tensor([[0.,-.2,.55,-.18,1.,-.1],[0.,-.22,.56,-.2,1.,-.12]],dtype=d).requires_grad_()
 lengths=torch.tensor([5,3]);frame,edge=mod.compatibility(ank,toe,geom,lengths);sc=mod.scales()
 # Independent construction of foot coordinates and scalar Gaussian factors.
 v=toe-ank;L=v.square().sum(-1).sqrt();u=v/L[...,None];up=torch.zeros_like(u);up[...,1]=1
 perp=up-u*u[...,1:2];perp=perp/perp.square().sum(-1,keepdim=True).sqrt()
 co=geom.reshape(b,3,2);pts=ank[:,:,None,:]+L[:,:,None,None]*(co[:,None,:,0,None]*u[:,:,None,:]+co[:,None,:,1,None]*perp[:,:,None,:])
 pitch=torch.asin(u[...,1]);flat=torch.atan(-(co[:,0,1]-co[:,1,1])/(co[:,0,0]-co[:,1,0]));ref_f=[];ref_e=[]
 for j in range(b):
  ff=[];ee=[]
  for i in range(t):
   vals=[]
   for s in range(7):
    h=pts[j,i,1 if s<5 else 2,1]
    hll=Normal(sc['air_height_mean'] if s==0 else 0.,sc['air_height_sd'] if s==0 else sc['contact_height_sd']).log_prob(h)
    pll=Normal(flat[j] if s in (1,2) else sc['other_pitch_mean'],sc['flat_pitch_sd'] if s in (1,2) else sc['other_pitch_sd']).log_prob(pitch[j,i])
    vals.append((hll+pll)*(i<int(lengths[j])))
   ff.append(torch.stack(vals))
  for i in range(t-1):
   rows=[]
   for p in range(7):
    vals=[]
    for s in range(7):
     stick=p==s and s in (1,3,5)
     slide=any(lo<=p<=lo+1 and lo<=s<=lo+1 for lo in (1,3,5)) and not stick
     sd=sc['stick_speed_sd' if stick else 'slide_speed_sd' if slide else 'free_speed_sd']
     v=(pts[j,i+1,1 if s<5 else 2]-pts[j,i,1 if s<5 else 2])[[0,2]]*20
     vals.append(Normal(0.,sd).log_prob(v).sum()*(i+1<int(lengths[j])))
    rows.append(torch.stack(vals))
   ee.append(torch.stack(rows))
  ref_f.append(torch.stack(ff));ref_e.append(torch.stack(ee))
 rf,re=torch.stack(ref_f),torch.stack(ref_e)
 g1=torch.autograd.grad(frame.sum()+edge.sum(),(ank,toe,geom),retain_graph=True)
 g2=torch.autograd.grad(rf.sum()+re.sum(),(ank,toe,geom))
 out=dict(frame=err(frame,rf),edge=err(edge,re),gradient=max(err(x,y) for x,y in zip(g1,g2)))
 assert max(out.values())<1e-7,out
 return out

def probability():
 from diffusions.diffusion import create_diffusion
 diffusion=create_diffusion(timestep_respacing='',noise_schedule='cosine',predict_xstart=True)
 torch.manual_seed(24);target=torch.randn(4,5,dtype=torch.float64);noisy=torch.randn_like(target);pred=torch.randn_like(target);ts=torch.tensor([0,1,20,49])
 got=continuous_token_vlb(target,noisy,pred,ts,diffusion)
 tm,_,tl=diffusion.q_posterior_mean_variance(target,noisy,ts)
 pm,_,pl=diffusion.q_posterior_mean_variance(pred,noisy,ts)
 ref=kl_divergence(Normal(tm,(tl*.5).exp()),Normal(pm,(pl*.5).exp())).sum(-1)
 ref[0]=-Normal(pm[0],(pl[0]*.5).exp()).log_prob(target[0]).sum()
 mean,seq=reduce_sequence_vlb(got,torch.tensor([0,0,1,1]),2,replicas=2,num_steps=50)
 expected=torch.stack((got[:2].sum(),got[2:].sum()))*25
 mu=torch.randn(6,dtype=torch.float64);v=torch.randn(6,dtype=torch.float64);a=torch.rand(6,dtype=torch.float64)+.5;c=torch.rand(6,dtype=torch.float64)+.5
 analytic=(torch.log(c/a)+(a.square()+(mu-v).square())/(2*c.square())-.5).sum()
 mv=kl_divergence(MultivariateNormal(mu,scale_tril=torch.diag(a)),MultivariateNormal(v,scale_tril=torch.diag(c)))
 out=dict(vlb_relative=float(((got-ref).abs()/(1+ref.abs())).max()),reduction=err(seq,expected),mean=err(mean,expected.mean()),geometry_diagonal_kl=err(analytic,mv))
 assert max(out.values())<2e-7,out
 return out
if __name__=='__main__':
 torch.set_num_threads(2)
 out=dict(chain=chain(),physical=physical(),probability=probability(),scope='Numerical correctness only; physical factors are virtual observation densities, not a normalized raw-motion distribution.')
 p=Path(__file__).parent/'results/probability_contracts.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
