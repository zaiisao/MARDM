"""Isolated normalized joint contact-transition residual with phase and bilateral context."""
from common import *
from torch import nn
import argparse
class Residual(nn.Module):
 def __init__(self):
  super().__init__()
  self.net=nn.Sequential(nn.Linear(7+7+7+5+2,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,7))
  nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,base,own,other,phase,side):
  x=torch.cat((base.clamp(-15,0)/5,torch.nn.functional.one_hot(own,7).float(),
   torch.nn.functional.one_hot(other,7).float(),phase,torch.nn.functional.one_hot(side,2).float()),-1)
  delta=self.net(x);delta=delta-delta.mean(-1,keepdim=True)
  return torch.log_softmax(base+delta,-1)
def phase(t,n):
 p=t.float()/(n.float()-1).clamp_min(1)
 return torch.stack((p,torch.sin(2*torch.pi*p),torch.cos(2*torch.pi*p),torch.sin(4*torch.pi*p),torch.cos(4*torch.pi*p)),-1)
def examples(z):
 paths=torch.tensor(z['paths']).long();lengths=torch.tensor(z['lengths']).long()
 edges=torch.tensor(z['edges']);b=len(paths)
 ids,t,s=torch.where((torch.arange(1,196)[None,:,None]<lengths[:,None,None]).expand(-1,-1,2))
 own=paths[ids,s,t];other=paths[ids,1-s,t];target=paths[ids,s,t+1]
 base=edges[ids,s,t,own];ph=phase(t+1,lengths[ids])
 return base,own,other,ph,s,target,ids
def fit_model(data,steps=800):
 torch.manual_seed(20261221);net=Residual();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
 base,own,other,ph,s,y,_=data
 rng=torch.Generator().manual_seed(42)
 for step in range(steps):
  ix=torch.randint(len(y),(1024,),generator=rng)
  loss=torch.nn.functional.nll_loss(net(base[ix],own[ix],other[ix],ph[ix],s[ix]),y[ix])
  opt.zero_grad();loss.backward();opt.step()
 return net.eval()
def scores(net,z):
 base,own,other,ph,s,y,ids=examples(z)
 out=[]
 with torch.no_grad():
  pred=torch.cat([net(base[i:i+8192],own[i:i+8192],other[i:i+8192],ph[i:i+8192],s[i:i+8192]) for i in range(0,len(y),8192)])
  a=base.gather(1,y[:,None]).squeeze(1);b=pred.gather(1,y[:,None]).squeeze(1)
  for i in range(len(z['lengths'])):
   mask=ids==i;out.append(float((b[mask]-a[mask]).mean()))
 return out
def stats(p,n):
 g=p[:,:n]!=0
 return np.array([(g[0]^g[1]).mean(),(g[0]&g[1]).mean(),g[0].mean(),g[1].mean(),
  (np.diff(p[:,:n],axis=-1)!=0).mean(),*[g[:,i].mean() for i in np.array_split(np.arange(n),3)]])
@torch.no_grad()
def sample(net,z):
 rng=np.random.default_rng(412);un=torch.tensor(rng.random((len(z['lengths']),8,196,2))).float()
 edge=torch.tensor(z['edges']);init=torch.tensor(z['init']);length=torch.tensor(z['lengths'])
 b=len(length);s=torch.arange(2)[None,None,:].expand(b,8,2)
 def draw(lp,u):return (u[...,None]>lp.exp().cumsum(-1)).sum(-1).clamp_max(6)
 cur=draw(init[:,None].expand(-1,8,-1,-1),un[:,:,0]);paths=[cur]
 bi=torch.arange(b)[:,None,None].expand(b,8,2)
 for t in range(195):
  base=edge[bi,s,t,cur]
  if net is not None:
   ph=phase(torch.full_like(cur,t+1),length[:,None,None].expand_as(cur))
   base=net(base,cur,cur.flip(-1),ph,s)
  cur=draw(base,un[:,:,t+1]);paths.append(cur)
 return torch.stack(paths,-1).numpy()
def evaluate():
 torch.set_num_threads(2)
 tr=dict(np.load(STORE/'contact_train.npz'));dev=dict(np.load(STORE/'contact_development.npz'))
 net=fit_model(examples(tr));torch.save(net.state_dict(),STORE/'contact_context_residual.pt')
 gains=scores(net,dev);train=scores(net,tr)
 a=sample(None,dev);b=sample(net,dev)
 target=np.stack([stats(p,n) for p,n in zip(dev['paths'],dev['lengths'])])
 def measure(v):return np.stack([np.mean([stats(p,n) for p in pp],0) for pp,n in zip(v,dev['lengths'])])
 ea=np.abs(measure(a)-target);eb=np.abs(measure(b)-target)
 names=['alternation','both_ground','left','right','switches','early_ground','middle_ground','late_ground']
 out=dict(train_score_gain=ci(train),development_score_gain=ci(gains),
  discrepancy_change={k:ci(eb[:,i]-ea[:,i]) for i,k in enumerate(names)},
  sha256=sha(STORE/'contact_context_residual.pt'),
  scope='Normalized conditional transitions given previous bilateral state, native logits, relative phase and side. Frozen model-derived paths, 8 common-uniform samples/source. Development only.')
 dump(STORE/'contact_context_cases.json',dict(score_gain=gains,baseline_error=ea.tolist(),repair_error=eb.tolist()))
 dump(HERE/'results/contact_context_development.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':evaluate()
