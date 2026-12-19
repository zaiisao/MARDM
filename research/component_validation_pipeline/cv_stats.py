"""Motion-cluster summaries and vectorized exact-chain sampling for diagnostics."""
import numpy as np
import torch
from models.foot_contact.chain import chain_marginals

def ci(values,seed=2026121901):
 x=np.asarray([v for v in values if v is not None and np.isfinite(v)],float)
 if not len(x):return dict(n=0,mean=None,ci95=None)
 rng=np.random.default_rng(seed)
 means=x[rng.integers(len(x),size=(2000,len(x)))].mean(1)
 return dict(n=len(x),mean=float(x.mean()),ci95=np.quantile(means,[.025,.975]).tolist())
def sample_chain(init,frame,edge,lengths,draws,gen):
 # Exact FFBS with batched categorical draws. Inputs are CPU log factors.
 b,t,k=frame.shape
 alpha=[init+frame[:,0]]
 for i in range(1,t):
  a=torch.logsumexp(alpha[-1][:,:,None]+edge[:,i-1],dim=1)+frame[:,i]
  alpha.append(torch.where((lengths>i)[:,None],a,alpha[-1]))
 alpha=torch.stack(alpha,1)
 last=(lengths-1).long()
 probs=alpha[torch.arange(b),last].softmax(-1)
 nxt=torch.multinomial(probs,draws,replacement=True,generator=gen).T
 out=torch.zeros(draws,b,t,dtype=torch.long)
 for i in range(t-1,-1,-1):
  active=lengths>i
  if i==t-1: cur=nxt
  else:
   logits=alpha[:,i][None]+edge[:,i].permute(0,2,1)[torch.arange(b)[None,:],nxt]
   cur=torch.multinomial(logits.softmax(-1).reshape(-1,k),1,generator=gen).reshape(draws,b)
   cur=torch.where((lengths==i+1)[None],nxt,cur)
  out[:,:,i]=torch.where(active[None],cur,torch.zeros_like(cur))
  nxt=cur
 return out
def path_stats(path,length):
 # one source, both feet [2,T]
 s=np.asarray(path)[:,:length]
 occ=np.bincount(s.ravel(),minlength=7)/s.size
 mat=np.zeros((7,7))
 np.add.at(mat,(s[:,:-1].ravel(),s[:,1:].ravel()),1)
 dur=[]
 for foot in s:
  cuts=np.r_[0,np.flatnonzero(np.diff(foot)!=0)+1,length]
  dur.extend((int(foot[a]),int(b-a)) for a,b in zip(cuts[:-1],cuts[1:]))
 durations={str(k):[v for state,v in dur if state==k] for k in range(7)}
 contact=s!=0
 return dict(occupancy=occ.tolist(),transition_counts=mat.tolist(),durations=durations,
  switches_per_s=float(np.diff(s,axis=1).astype(bool).sum()/2/(max(length-1,1)/20)),
  both_air=float((~contact[0]&~contact[1]).mean()),both_ground=float((contact[0]&contact[1]).mean()),
  left_only=float((contact[0]&~contact[1]).mean()),right_only=float((contact[1]&~contact[0]).mean()))
