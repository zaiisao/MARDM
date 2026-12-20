"""Test lagged cross-foot information beyond same-foot transitions."""
from common import *
import argparse
def unpack(z):
 t=z['times'];p=z['paths'];idx=np.arange(len(t))[:,None]
 prev=np.stack([p[idx,s,t-1] for s in range(2)],-1)
 return torch.tensor(z['lp']),torch.tensor(z['target']).long(),torch.tensor(prev).long()
def params(raw,lag):
 u=raw[:14].reshape(2,7);u=u-u.mean(-1,keepdim=True)
 b=raw[14:].reshape(2,7,7) if lag else raw.new_zeros(2,7,7)
 b=b-b.mean(-1,keepdim=True)-b.mean(-2,keepdim=True)+b.mean((-1,-2),keepdim=True)
 return u,b
def logits(lp,prev,u,b):
 return torch.stack([lp[...,s,:]+u[s]+b[s,prev[...,1-s],:] for s in range(2)],-2)
def fit():
 with np.load(STORE/'contact_train.npz') as z: lp,y,p=unpack(z)
 out={}
 for mode in ('independent','lag'):
  lag=mode=='lag';raw=torch.zeros(112 if lag else 14,requires_grad=True)
  opt=torch.optim.LBFGS([raw],max_iter=70,line_search_fn='strong_wolfe')
  def closure():
   opt.zero_grad();u,b=params(raw,lag);v=logits(lp,p,u,b)
   loss=torch.nn.functional.cross_entropy(v.reshape(-1,7),y.reshape(-1))+.001*raw.square().mean()
   loss.backward();return loss
  opt.step(closure);out[mode]=params(raw.detach(),lag)
 torch.save(out,STORE/'contact_lag.pt')
 dump(STORE/'contact_lag_fit.json',dict(method='side-specific centered cross-foot previous-state logit correction',sha256=sha(STORE/'contact_lag.pt')))
def stat(p):
 g=p!=0
 return dict(alternation=float((g[0]^g[1]).mean()),both=float((g[0]&g[1]).mean()),left=float(g[0].mean()),right=float(g[1].mean()))
def evaluate(split):
 z=dict(np.load(STORE/f'contact_{split}.npz'));lp,y,prev=unpack(z)
 w=torch.load(STORE/'contact_lag.pt',weights_only=True)
 scores={}
 for k,(u,b) in w.items():
  v=logits(lp,prev,u,b).log_softmax(-1)
  scores[k]=v.gather(-1,y[...,None]).squeeze(-1).mean((-1,-2)).numpy()
 # Destroy only cross-foot lag alignment, retaining each source's marginal state counts.
 rng=np.random.default_rng(2026122021);sh=prev[torch.tensor(rng.permutation(len(prev)))]
 u,b=w['lag'];v=logits(lp,sh,u,b).log_softmax(-1)
 scores['shuffled_lag']=v.gather(-1,y[...,None]).squeeze(-1).mean((-1,-2)).numpy()
 uniforms=rng.random((len(y),8,196));gen={}
 for name,(u,b) in dict(baseline=(torch.zeros(2,7),torch.zeros(2,7,7)),**w).items():
  u=u.numpy();b=b.numpy();arr=[]
  for i,n in enumerate(z['lengths']):
   path=np.zeros((8,2,n),dtype=int);cur=np.zeros((8,2),dtype=int)
   for t in range(n):
    if t==0:v=np.broadcast_to(z['init'][i],(8,2,7)).copy()
    else:
     e=z['edges'][i,:,t-1]
     v=np.stack([e[s,cur[:,s],:]+u[s]+b[s,cur[:,1-s],:] for s in range(2)],1)
    p=np.exp(v-v.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
    cur=(uniforms[i,:,t,None,None]>p.cumsum(-1)).sum(-1).clip(0,6);path[:,:,t]=cur
   ss=[stat(p) for p in path];arr.append({k:np.mean([s[k] for s in ss]) for k in ss[0]})
  gen[name]=arr
 target=[stat(p[:,:n]) for p,n in zip(z['paths'],z['lengths'])]
 dif={k:ci([abs(a[k]-t[k])-abs(b[k]-t[k]) for a,b,t in zip(gen['lag'],gen['independent'],target)]) for k in target[0]}
 result=dict(n=len(y),scores={k:ci(v) for k,v in scores.items()},paired={k:ci(scores['lag']-scores[k]) for k in ('independent','shuffled_lag')},
  discrepancy_change=dif,scope='Model-derived FFBS paths; nats per foot-transition. Not independent contact truth.')
 dump(STORE/f'contact_lag_{split}_cases.json',dict(scores={k:v.tolist() for k,v in scores.items()},generated=gen,target=target))
 dump(HERE/f'results/contact_lag_{split}.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','evaluate']);p.add_argument('--split',default='development');a=p.parse_args()
 fit() if a.stage=='fit' else evaluate(a.split)
