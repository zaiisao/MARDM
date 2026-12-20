"""Length-relative transition calibration over the frozen absolute-time prior."""
from common import *
from contact_lag import unpack
import argparse
def basis(t,n):
 p=(t/(n-1)).clip(0,1)*2
 return torch.stack(((1-p).clamp_min(0),1-(p-1).abs(),(p-1).clamp_min(0)),-1)
def unpack_phase(z):
 lp,y,prev=unpack(z)
 b=basis(torch.tensor(z['times']).float(),torch.tensor(z['lengths']).float()[:,None])
 return lp,y,prev,b
def params(raw,phase):
 u=raw[:14].reshape(2,7);u=u-u.mean(-1,keepdim=True)
 b=raw[14:].reshape(2,3,7,7) if phase else raw.new_zeros(2,3,7,7)
 b=b-b.mean(-1,keepdim=True);b=b-b.mean(1,keepdim=True)
 return u,b
def logits(lp,prev,bas,u,b):
 return torch.stack([lp[...,s,:]+u[s]+torch.einsum('...k,...kj->...j',bas,b[s,:,prev[...,s],:].movedim(0,-2))
  for s in range(2)],-2)
def fit():
 with np.load(STORE/'contact_train.npz') as z:lp,y,prev,bas=unpack_phase(z)
 out={}
 for name in ('constant','phase'):
  phase=name=='phase';raw=torch.zeros(14+(294 if phase else 0),requires_grad=True)
  opt=torch.optim.LBFGS([raw],max_iter=70,line_search_fn='strong_wolfe')
  def closure():
   opt.zero_grad();u,b=params(raw,phase);v=logits(lp,prev,bas,u,b)
   loss=torch.nn.functional.cross_entropy(v.reshape(-1,7),y.reshape(-1))+.001*raw.square().mean()
   loss.backward();return loss
  opt.step(closure);out[name]=params(raw.detach(),phase)
 torch.save(out,STORE/'contact_phase.pt')
 dump(STORE/'contact_phase_fit.json',dict(method='length-relative three-knot centered transition logit residual',sha256=sha(STORE/'contact_phase.pt')))
def phase_stats(path,n):
 g=(path[:,:n]!=0).astype(float)
 return np.stack([g[:,idx].mean(-1) for idx in np.array_split(np.arange(n),3)])
def evaluate(split):
 z=dict(np.load(STORE/f'contact_{split}.npz'));lp,y,prev,bas=unpack_phase(z)
 w=torch.load(STORE/'contact_phase.pt',weights_only=True);scores={};gen={}
 for name,(u,b) in w.items():
  v=logits(lp,prev,bas,u,b).log_softmax(-1)
  scores[name]=v.gather(-1,y[...,None]).squeeze(-1).mean((-1,-2)).numpy()
 rng=np.random.default_rng(2026122090);unif=rng.random((len(y),8,196))
 for name,(u,b) in w.items():
  u=u.numpy();b=b.numpy();allstats=[]
  for i,n in enumerate(z['lengths']):
   paths=np.zeros((8,2,n),int);cur=np.zeros((8,2),int)
   for t in range(n):
    if t==0:v=np.broadcast_to(z['init'][i],(8,2,7)).copy()
    else:
     p=(t/(n-1))*2;bb=np.array([max(1-p,0),1-abs(p-1),max(p-1,0)])
     v=np.stack([z['edges'][i,s,t-1,cur[:,s]]+u[s]+np.einsum('k,bkj->bj',bb,b[s,:,cur[:,s],:])
       for s in range(2)],1)
    pr=np.exp(v-v.max(-1,keepdims=True));pr/=pr.sum(-1,keepdims=True)
    cur=(unif[i,:,t,None,None]>pr.cumsum(-1)).sum(-1).clip(0,6);paths[:,:,t]=cur
   allstats.append(np.mean([phase_stats(p,n) for p in paths],0))
  gen[name]=np.stack(allstats)
 target=np.stack([phase_stats(p,n) for p,n in zip(z['paths'],z['lengths'])])
 err={k:np.abs(v-target).mean((1,2)) for k,v in gen.items()}
 out=dict(n=len(y),scores={k:ci(v) for k,v in scores.items()},
  paired_score=ci(scores['phase']-scores['constant']),
  phase_occupancy_error={k:ci(v) for k,v in err.items()},
  paired_phase_error=ci(err['phase']-err['constant']),
  scope='Posterior-derived paths, normalized length phase; eight common-random-number prior draws per source.')
 dump(STORE/f'contact_phase_{split}_cases.json',dict(scores={k:v.tolist() for k,v in scores.items()},phase_error={k:v.tolist() for k,v in err.items()}))
 dump(HERE/f'results/contact_phase_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','evaluate']);p.add_argument('--split',default='development');a=p.parse_args()
 fit() if a.stage=='fit' else evaluate(a.split)
