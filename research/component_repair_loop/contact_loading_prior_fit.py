"""Fit a normalized bilateral prior tilt using independent binary loading labels."""
from common import *
from scipy.optimize import linear_sum_assignment
import argparse

CATS=('hopping_jumping','running','stairs','stationary_other','walking')
BIN=torch.tensor([2*int(a>0)+int(b>0) for a in range(7) for b in range(7)])
BFOOT=torch.arange(7)>0

def load(split,d):
 z=np.load(STORE/f'sensor_{split}.npz')
 rows=read(STORE/f'sensor_{split}_manifest.json')
 return (torch.tensor(z['init'],device=d).float(),torch.tensor(z['prior'],device=d).float(),
         torch.tensor(z['truth'],device=d).long(),torch.tensor([CATS.index(r['category']) for r in rows],device=d),rows)

def tilt(w,cat,t):
 # Shared plus centered action effects, linearly varying over normalized time.
 v=w[0]+(w[1:]-w[1:].mean(0))[cat]
 u=torch.linspace(-1,1,t,device=w.device,dtype=w.dtype)
 return v[:,0,None]+u[None,:,None,None]*v[:,1,None]

def nll(init,edge,truth,delta):
 b,_,t=truth.shape;d=init.device
 bins=BIN.to(d);foot=BFOOT.to(d)
 truthbin=2*truth[:,0]+truth[:,1]
 allowed=bins[None,None,:]==truthbin[:,:,None]
 start=(init[:,0,:,None]+init[:,1,None,:]).reshape(b,49)
 first=torch.logsumexp(start.masked_fill(~allowed[:,0],-1e9),-1)
 alpha=start.masked_fill(~allowed[:,0],-1e9).reshape(b,7,7)-first[:,None,None]
 losses=[]
 for k in range(t-1):
  e=edge[:,:,k]  # B,2,7,7, normalized native transitions
  # Sum native next-state probabilities over binary destination classes.
  bp=torch.stack([torch.stack([torch.logsumexp(e[:,s,:,foot==v],-1) for v in (False,True)],-1)
                  for s in range(2)],1)
  # Native probability of each joint binary destination for each fine previous pair.
  dest=(bp[:,0,:,None,:,None]+bp[:,1,None,:,None,:]).reshape(b,49,4)
  bias=delta[:,k][:,bins,:]  # B,49,4
  norm=torch.logsumexp(dest+bias,-1).reshape(b,7,7)
  a=alpha-norm
  # Factorized native fine-state transition, summing previous left then right.
  a=torch.logsumexp(a[:,:,:,None]+e[:,1,None,:,:],dim=2) # B,prevL,nextR
  a=torch.logsumexp(a[:,:,None,:]+e[:,0,:,:,None],dim=1) # B,nextL,nextR
  chosen=delta[:,k].gather(2,truthbin[:,k+1,None,None].expand(-1,4,1)).squeeze(-1)
  # Previous binary state is observed, so its bias is constant over valid fine states.
  a=a+chosen.gather(1,truthbin[:,k,None]).reshape(b,1,1)
  a=a.reshape(b,49).masked_fill(~allowed[:,k+1],-1e9).reshape(b,7,7)
  # Normalize each filtering step to avoid numerical drift.
  scale=torch.logsumexp(a.flatten(1),-1)
  losses.append(scale)
  alpha=a-scale[:,None,None]
 return -(first+torch.stack(losses,-1).sum(-1))/t

@torch.no_grad()
def sample(init,edge,delta,uniform):
 b,_,t,_,_=edge.shape;d=init.device;bins=BIN.to(d)
 start=(init[:,0,:,None]+init[:,1,None,:]).reshape(b,49).log_softmax(-1)
 def draw(lp,u):return (u[...,None]>lp.exp().cumsum(-1)).sum(-1).clamp_max(48)
 cur=draw(start[:,None,:].expand(-1,uniform.shape[1],-1),uniform[:,:,0])
 paths=[bins[cur]];bi=torch.arange(b,device=d)[:,None]
 for k in range(t):
  left=cur//7;right=cur%7
  base=(edge[bi,0,k,left,:,None]+edge[bi,1,k,right,None,:]).flatten(-2)
  bias=delta[:,k][bi,bins[cur]][...,bins]
  cur=draw((base+bias).log_softmax(-1),uniform[:,:,k+1]);paths.append(bins[cur])
 return torch.stack(paths,-1)

def stat(p):
 # p is binary joint state 0..3, shape B,draw,T
 l=p//2;r=p%2
 return dict(left=l.float().mean(-1),right=r.float().mean(-1),
  alternation=(l!=r).float().mean(-1),both=(l*r).float().mean(-1),
  switches=((l[...,1:]!=l[...,:-1]).float().mean(-1)+(r[...,1:]!=r[...,:-1]).float().mean(-1))/2)

def fit(d):
 ini,ed,y,c,_=load('train',d);torch.manual_seed(2026126700)
 w=torch.zeros(1+len(CATS),2,4,4,device=d,requires_grad=True)
 opt=torch.optim.Adam([w],lr=.02);rng=np.random.default_rng(2026126700);hist=[]
 for step in range(200):
  ix=torch.tensor(rng.integers(len(y),size=32),device=d)
  delta=tilt(w,c[ix],39)
  loss=nll(ini[ix],ed[ix],y[ix],delta).mean()+.001*w.square().mean()
  opt.zero_grad();loss.backward()
  if not torch.isfinite(w.grad).all():raise RuntimeError('Nonfinite gradient')
  opt.step()
  if (step+1)%50==0:hist.append(dict(step=step+1,loss=float(loss.detach())))
 torch.save(w.detach().cpu(),STORE/'contact_loading_prior_tilt.pt')
 dump(HERE/'results/contact_loading_prior_fit.json',dict(history=hist,sha256=sha(STORE/'contact_loading_prior_tilt.pt'),
  scope='Official UnderPressure training subjects only. Binary loading is a proxy for non-airborne state, not seven-state truth.'))

@torch.no_grad()
def evaluate(split,d):
 ini,ed,y,c,rows=load(split,d);w=torch.load(STORE/'contact_loading_prior_tilt.pt',map_location=d,weights_only=True)
 rng=np.random.default_rng(2026126701);u=torch.tensor(rng.random((len(y),16,40)),device=d).float()
 truth=2*y[:,0]+y[:,1];target=stat(truth[:,None,:]);target={k:v[:,0] for k,v in target.items()}
 # A one-row roll is ineffective for category-sorted manifests. Preserve the
 # category histogram while maximizing the number of changed action labels.
 cats=c.cpu().numpy();rng2=np.random.default_rng(2026126702)
 cost=(cats[:,None]==cats[None,:])*1000000+rng2.random((len(cats),len(cats)))
 _,perm=linear_sum_assignment(cost)
 shuffled=c[torch.tensor(perm,device=d)]
 variants={'native':torch.zeros(len(y),39,4,4,device=d),'correct':tilt(w,c,39),
           'shuffled':tilt(w,shuffled,39)}
 scores={};errs={}
 for name,delta in variants.items():
  scores[name]=nll(ini,ed,y,delta).cpu().numpy()
  samplepaths=sample(ini,ed,delta,u);ss=stat(samplepaths)
  errs[name]={k:(v.mean(1)-target[k]).abs().cpu().numpy() for k,v in ss.items()}
 groups={}
 for i,r in enumerate(rows):groups.setdefault((r['subject'],r['sequence']),[]).append(i)
 def aggregate(a):return [float(np.mean(a[ix])) for ix in groups.values()]
 out=dict(shuffled_changed_fraction=float((shuffled!=c).float().mean()),split=split,subjects=sorted({r['subject'] for r in rows}),n_sequences=len(groups),
  nll={k:ci(aggregate(v)) for k,v in scores.items()},
  paired_nll={k:ci(aggregate(scores['correct']-scores[k])) for k in ('native','shuffled')},
  discrepancy={k:{m:ci(aggregate(v)) for m,v in e.items()} for k,e in errs.items()},
  paired_discrepancy={k:ci(aggregate(errs['correct'][k]-errs['native'][k])) for k in errs['native']},
  scope='Binary loading, not seven-state truth. Native geometry and text logits remain fixed; shuffled only changes the added action tilt. Six training subjects, S7 development, S8–S10 previously inspected. Sequence bootstrap, 16 paired draws.')
 out['gate_pass']=bool(out['paired_nll']['native']['ci95'][1]<0 and out['paired_nll']['shuffled']['ci95'][1]<0 and
  all(v['ci95'][1]<=.05 for v in out['paired_discrepancy'].values()))
 dump(HERE/f'results/contact_loading_prior_{split}_matched.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','development','confirmation']);a=p.parse_args()
 d=device();fit(d) if a.stage=='fit' else evaluate(a.stage,d)
