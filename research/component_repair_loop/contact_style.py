"""Normalized sequence-level switching-style mixture over native contact logits."""
from common import *
from contact_prior_dispersion import stats
import argparse

def unpack(z):
 p=torch.tensor(z['paths']).long();l=torch.tensor(z['lengths']).long()
 edges=torch.tensor(z['edges']).float()
 prev=p[:,:,:-1];target=p[:,:,1:]
 b=torch.arange(len(p))[:,None,None].expand_as(prev)
 side=torch.arange(2)[None,:,None].expand_as(prev)
 t=torch.arange(195)[None,None,:].expand_as(prev)
 base=edges[b,side,t,prev]
 mask=t<l[:,None,None]-1
 return base,prev,target,mask,l

def scores(data,offset):
 base,prev,y,mask,l=data
 change=(torch.arange(7)[None,None,None,:]!=prev[...,None]).float()
 logits=base[:,None]+offset[None,:,None,None,None]*change[:,None]
 ll=logits.log_softmax(-1).gather(-1,y[:,None,...,None].expand(-1,len(offset),-1,-1,1)).squeeze(-1)
 return (ll*mask[:,None]).sum((2,3))

def fit_data(z,k):
 data=unpack(z)
 raw=torch.tensor([-.5,.5] if k==2 else [0.],requires_grad=True)
 mix=torch.zeros(k,requires_grad=True)
 opt=torch.optim.LBFGS([raw,mix],max_iter=60,line_search_fn='strong_wolfe')
 def closure():
  opt.zero_grad()
  s=scores(data,raw)
  loss=-torch.logsumexp(s+mix.log_softmax(0),1).mean()/data[-1].float().mean()/2+.001*raw.square().mean()
  loss.backward();return loss
 opt.step(closure)
 return raw.detach(),mix.detach().log_softmax(0)

def sample(z,offset,logmix,reps=64,seed=2026122051):
 edge=torch.tensor(z['edges']);init=torch.tensor(z['init']);b=len(init)
 rng=torch.Generator().manual_seed(seed)
 bi=torch.arange(b)[:,None,None].expand(b,reps,2)
 side=torch.arange(2)[None,None,:].expand(b,reps,2)
 u=torch.rand(b,reps,generator=rng)
 style=(u[...,None]>logmix.exp().cumsum(0)).sum(-1).clamp_max(len(offset)-1)
 bias=offset[style][:,:,None,None]
 states=torch.arange(7)[None,None,None,:]
 def draw(logits):
  u=torch.rand(b,reps,2,1,generator=rng)
  return (u>logits.softmax(-1).cumsum(-1)).sum(-1).clamp_max(6)
 cur=draw(init[:,None].expand(-1,reps,-1,-1));out=[cur]
 for t in range(195):
  logits=edge[bi,side,t,cur]+bias*(states!=cur[...,None])
  cur=draw(logits);out.append(cur)
 return torch.stack(out,-1).numpy()

def synthetic():
 # Known persistent style with informative switching and variable lengths.
 rng=np.random.default_rng(2026122052);n=256
 base=np.full((n,2,195,7,7),-8,dtype='float32')
 for a in range(7):
  base[:,:,:,a,a]=2
  base[:,:,:,a,(a+1)%7]=0
 base=torch.tensor(base).log_softmax(-1).numpy()
 init=np.full((n,2,7),-8,dtype='float32');init[:,:,0]=0
 z=dict(edges=base,init=init,lengths=rng.integers(80,197,n))
 z['paths']=sample(z,torch.tensor([-1.,1.]),torch.log(torch.tensor([.4,.6])),1,2026122053)[:,0]
 off,mix=fit_data({k:v[:192] for k,v in z.items()},2)
 data=unpack({k:v[192:] for k,v in z.items()})
 score=lambda o,m:torch.logsumexp(scores(data,o)+m,1)/(2*(data[-1]-1))
 base_score=score(torch.zeros(1),torch.zeros(1))
 return dict(offset=off.tolist(),weights=mix.exp().tolist(),heldout_gain=ci((score(off,mix)-base_score).numpy()))
def fit():
 torch.set_num_threads(2)
 syn=synthetic()
 with np.load(STORE/'contact_train.npz') as z:
  tr={k:z[k] for k in ('paths','lengths','edges','init')}
 w={k:fit_data(tr,n) for k,n in [('single',1),('mixture',2)]}
 path=STORE/'contact_style.pt';torch.save(w,path)
 dump(HERE/'results/contact_style_fit.json',dict(synthetic=syn,parameters={k:[v[0].tolist(),v[1].exp().tolist()] for k,v in w.items()},sha256=sha(path)))
def evaluate(split):
 torch.set_num_threads(2)
 z=dict(np.load(STORE/f'contact_{split}.npz'));data=unpack(z)
 weights=torch.load(STORE/'contact_style.pt',weights_only=True)
 weights['native']=(torch.zeros(1),torch.zeros(1))
 target=stats(z['paths'][:,None],z['lengths'])[:,0];scores_by={};stat={}
 for k,(off,mix) in weights.items():
  scores_by[k]=(torch.logsumexp(scores(data,off)+mix,1)/(2*(data[-1]-1))).numpy()
  stat[k]=stats(sample(z,off,mix),z['lengths'])
 names=['left','right','alternation','switch','phase','laterality']
 out=dict(n=len(target),score_gain={b:ci(scores_by['mixture']-scores_by[b]) for b in ('native','single')},metrics={})
 for k,p in stat.items():
  lo,hi=np.quantile(p,[.05,.95],axis=1)
  out['metrics'][k]={name:dict(coverage=ci(((target[:,j]>=lo[:,j])&(target[:,j]<=hi[:,j])).astype(float)),
   absolute_error=ci(np.abs(p[:,:,j].mean(1)-target[:,j]))) for j,name in enumerate(names)}
 m=out['metrics']
 out['gate_pass']=bool(all(v['ci95'][0]>0 for v in out['score_gain'].values()) and
  all(abs(m['mixture'][k]['coverage']['mean']-.9)<abs(m['native'][k]['coverage']['mean']-.9) for k in ('switch','alternation')) and
  all(m['mixture'][k]['absolute_error']['mean']-m['native'][k]['absolute_error']['mean']<=.05 for k in names))
 out['scope']='Shared sequence style, exact path likelihood and 64 common-random-number predictive draws. Posterior paths are model-derived.'
 np.savez_compressed(STORE/f'contact_style_{split}_cases.npz',target=target,**{k+'_stats':v for k,v in stat.items()},**{k+'_score':v for k,v in scores_by.items()})
 dump(HERE/f'results/contact_style_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','evaluate']);p.add_argument('--split',default='development');a=p.parse_args()
 fit() if a.stage=='fit' else evaluate(a.split)
