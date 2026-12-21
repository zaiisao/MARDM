"""Pinned historical posterior sampling and length-bucket schedule (ac6da9c)."""
import numpy as np

def n(x):return x.detach().double().cpu().numpy()

def safe_log(x):return np.log(np.maximum(x,1e-300))

def posterior_logs(init,frame,edge,length):
    # Log-space messages retain probabilities below floating-point exp underflow.
    b,t,k=frame.shape
    alpha=np.empty_like(frame);alpha[:,0]=init+frame[:,0]
    for i in range(1,t):
        nxt=np.logaddexp.reduce(alpha[:,i-1,:,None]+edge[:,i-1],axis=1)+frame[:,i]
        alpha[:,i]=np.where((length>i)[:,None],nxt,alpha[:,i-1])
    beta=np.zeros_like(frame)
    for i in range(t-2,-1,-1):
        nxt=np.logaddexp.reduce(edge[:,i]+frame[:,i+1,None,:]+beta[:,i+1,None,:],axis=-1)
        beta[:,i]=np.where((length>i+1)[:,None],nxt,0)
    z=np.logaddexp.reduce(alpha[:,-1],axis=-1)
    lg=alpha+beta-z[:,None,None]
    lc=edge+frame[:,1:,None,:]+beta[:,1:,None,:]-beta[:,:-1,:,None]
    lx=alpha[:,:-1,:,None]+edge+frame[:,1:,None,:]+beta[:,1:,None,:]-z[:,None,None,None]
    valid=np.arange(1,t)[None]<length[:,None]
    return np.exp(lg),np.where(valid[...,None,None],np.exp(lx),0),lg,lc

def sample(init,edge,uniform):
    # init [B,7], edge [B,T-1,7,7], uniform [B,S,T]
    b,s,t=uniform.shape
    paths=np.zeros((b,s,t),dtype=np.int64)
    paths[:,:,0]=(uniform[:,:,0,None]>np.cumsum(np.exp(init),-1)[:,None,:]).sum(-1).clip(0,6)
    probs=np.exp(edge);bi=np.arange(b)[:,None]
    for i in range(1,t):
        p=probs[bi,i-1,paths[:,:,i-1]]
        paths[:,:,i]=(uniform[:,:,i,None]>np.cumsum(p,-1)).sum(-1).clip(0,6)
    return paths

def sample_posterior(g,x,u):
    init=safe_log(g[:,0]);cond=x/np.maximum(g[:,:-1,:,None],1e-300)
    cond=cond/np.maximum(cond.sum(-1,keepdims=True),1e-300)
    # Unreachable rows do not affect valid paths.
    cond=np.where(cond.sum(-1,keepdims=True)>0,cond,1/7)
    return sample(init,safe_log(cond),u)

def schedule(ds,epoch,batch):
    from .adapter import entries
    items=entries(ds)
    rng=np.random.default_rng(3407+epoch)
    lens=np.array([min(b-a,196) for i,c,a,b in items])
    order=np.argsort(lens+rng.uniform(-4,4,len(lens)))
    batches=[order[i:i+batch].tolist() for i in range(0,len(order),batch)]
    rng.shuffle(batches)
    return [[items[i] for i in b] for b in batches]
