"""Fit a normalized explicit-duration correction to the contact prior."""
from common import *
from torch import nn
import argparse
BUCKETS=[1,2,4,8,16,32]
def bucket(age):
 return torch.bucketize(age.contiguous(),torch.tensor(BUCKETS,device=age.device),right=False)
def data(z):
 p=torch.tensor(z['paths']).long();n=torch.tensor(z['lengths']).long();e=torch.tensor(z['edges'])
 ages=torch.ones_like(p);a=ages[:,:,0]
 for t in range(1,196):
  a=torch.where(p[:,:,t]==p[:,:,t-1],a+1,torch.ones_like(a));ages[:,:,t]=a
 i,s,t=torch.where((torch.arange(195)[None,None,:]+1<n[:,None,None]).expand(-1,2,-1))
 prev=p[i,s,t];cur=p[i,s,t+1];age=ages[i,s,t]
 return e[i,s,t,prev],prev,cur,age,s,i
def features(prev,age,side,duration):
 state=torch.nn.functional.one_hot(prev,7).float()
 sd=torch.nn.functional.one_hot(side,2).float()
 if not duration:return state
 bins=torch.nn.functional.one_hot(bucket(age),7).float()
 return (state[:,:,None]*bins[:,None,:]).reshape(-1,49)
def logits(base,prev,age,side,w):
 f=features(prev,age,side,len(w)>7);v=f@w
 return (base+torch.nn.functional.one_hot(prev,7).float()*v[:,None]).log_softmax(-1)
def fit():
 z=dict(np.load(STORE/'contact_train.npz'));base,prev,cur,age,side,_=data(z)
 result={}
 for name,dur in [('constant',False),('duration',True)]:
  w=torch.zeros(49 if dur else 7,requires_grad=True)
  opt=torch.optim.LBFGS([w],max_iter=60,line_search_fn='strong_wolfe')
  def closure():
   opt.zero_grad();loss=torch.nn.functional.nll_loss(logits(base,prev,age,side,w),cur)+.001*w.square().mean()
   loss.backward();return loss
  opt.step(closure);result[name]=w.detach()
 torch.save(result,STORE/'contact_duration.pt')
def episodes(path,n):
 p=path[:,:n];ret=[]
 for s in range(2):
  cuts=np.r_[0,np.where(np.diff(p[s])!=0)[0]+1,n]
  ret.extend(np.diff(cuts).tolist())
 return np.array([np.histogram(ret,bins=[1,2,3,5,9,17,33,197])[0].sum() and 0]) if False else np.array([(np.array(ret)>k).mean() for k in (1,2,4,8,16,32)])
@torch.no_grad()
def sample(z,w):
 n=torch.tensor(z['lengths']);e=torch.tensor(z['edges']);init=torch.tensor(z['init'])
 b=len(n);rng=np.random.default_rng(20261223);u=torch.tensor(rng.random((b,8,2,196))).float()
 def draw(lp,v):return (v[...,None]>lp.exp().cumsum(-1)).sum(-1).clamp_max(6)
 cur=draw(init[:,None].expand(-1,8,-1,-1),u[:,:,:,0]);out=[cur];age=torch.ones_like(cur)
 bi=torch.arange(b)[:,None,None];s=torch.arange(2)[None,None,:].expand(b,8,2)
 for t in range(195):
  base=e[bi,s,t,cur]
  lp=base if w is None else logits(base.reshape(-1,7),cur.flatten(),age.flatten(),s.flatten(),w).reshape(b,8,2,7)
  nxt=draw(lp,u[:,:,:,t+1]);age=torch.where(nxt==cur,age+1,torch.ones_like(age));cur=nxt;out.append(cur)
 return torch.stack(out,-1).numpy()
def evaluate(split):
 z=dict(np.load(STORE/f'contact_{split}.npz'));w=torch.load(STORE/'contact_duration.pt',weights_only=True)
 base,prev,cur,age,side,ids=data(z);N=len(z['lengths'])
 scores={};err={};target=np.stack([episodes(p,n) for p,n in zip(z['paths'],z['lengths'])])
 for name,v in [('native',None),*w.items()]:
  pred=base if v is None else logits(base,prev,age,side,v)
  ll=pred.gather(1,cur[:,None]).squeeze(1)
  scores[name]=np.array([float(ll[ids==i].mean()) for i in range(N)])
  paths=sample(z,v)
  stats=np.stack([np.mean([episodes(p,n) for p in pp],0) for pp,n in zip(paths,z['lengths'])])
  err[name]=np.abs(stats-target).mean(-1)
 result=dict(score_gain=ci(scores['duration']-scores['constant']),
  native_score_gain=ci(scores['duration']-scores['native']),
  duration_discrepancy_change=ci(err['duration']-err['constant']),
  native_discrepancy_change=ci(err['duration']-err['native']),
  scope='Episode survival probabilities over six duration thresholds; eight paired draws per source. Model-derived paths.')
 result['gate_pass']=bool(result['score_gain']['ci95'][0]>0 and result['duration_discrepancy_change']['ci95'][1]<0 and result['native_discrepancy_change']['ci95'][1]<0)
 dump(STORE/f'contact_duration_{split}_cases.json',dict(scores={k:v.tolist() for k,v in scores.items()},errors={k:v.tolist() for k,v in err.items()}))
 dump(HERE/f'results/contact_duration_{split}.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':
 torch.set_num_threads(2);p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','evaluate']);p.add_argument('--split',default='development');a=p.parse_args()
 fit() if a.stage=='fit' else evaluate(a.split)
