"""Test a normalized simultaneous bilateral interaction absent from independent-foot priors."""
from common import *
from contact_context_residual import phase,stats
from torch import nn
class Joint(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Linear(33,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,49))
  nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,base,prev,ph):
  x=torch.cat((base.clamp(-15,0).reshape(*base.shape[:-2],14)/5,
    torch.nn.functional.one_hot(prev,7).float().reshape(*prev.shape[:-1],14),ph),-1)
  d=self.net(x).reshape(*x.shape[:-1],7,7)
  d=d-d.mean(-1,keepdim=True)-d.mean(-2,keepdim=True)+d.mean((-1,-2),keepdim=True)
  logits=base[...,0,:,None]+base[...,1,None,:]+d
  return logits.flatten(-2).log_softmax(-1)
def examples(z):
 p=torch.tensor(z['paths']);l=torch.tensor(z['lengths']);e=torch.tensor(z['edges'])
 i,t=torch.where(torch.arange(1,196)[None]<l[:,None])
 prev=p[i,:,t-1];y=p[i,:,t];base=e[i[:,None],torch.arange(2)[None],t[:,None]-1,prev]
 return base,prev,phase(t,l[i]),y[:,0]*7+y[:,1],i
def fit(data):
 base,prev,ph,y,_=data;torch.manual_seed(20261222);net=Joint()
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001);rng=torch.Generator().manual_seed(42)
 for _ in range(800):
  ix=torch.randint(len(y),(1024,),generator=rng)
  loss=torch.nn.functional.nll_loss(net(base[ix],prev[ix],ph[ix]),y[ix]);opt.zero_grad();loss.backward();opt.step()
 return net.eval()
@torch.no_grad()
def score(net,z):
 b,p,ph,y,ids=examples(z);base=b[:,0,:,None]+b[:,1,None,:];base=base.flatten(1).log_softmax(-1)
 pred=torch.cat([net(b[i:i+8192],p[i:i+8192],ph[i:i+8192]) for i in range(0,len(y),8192)])
 gain=(pred-base).gather(1,y[:,None]).squeeze(1)
 return [float(gain[ids==i].mean()) for i in range(len(z['lengths']))]
@torch.no_grad()
def sample(net,z):
 b=len(z['lengths']);n=torch.tensor(z['lengths']);e=torch.tensor(z['edges']);init=torch.tensor(z['init'])
 un=torch.tensor(np.random.default_rng(412).random((b,8,196))).float()
 def draw(lp,u):return (u[...,None]>lp.exp().cumsum(-1)).sum(-1).clamp_max(lp.shape[-1]-1)
 ini=(init[:,0,:,None]+init[:,1,None,:]).flatten(1).log_softmax(-1)
 v=draw(ini[:,None,:].expand(-1,8,-1),un[:,:,0]);cur=torch.stack((v//7,v%7),-1);out=[cur]
 bi=torch.arange(b)[:,None,None];s=torch.arange(2)[None,None,:]
 for t in range(195):
  base=e[bi,s,t,cur]
  if net is None:lp=(base[:,:,0,:,None]+base[:,:,1,None,:]).flatten(-2).log_softmax(-1)
  else:lp=net(base,cur,phase(torch.full((b,8),t+1),n[:,None].expand(b,8)))
  v=draw(lp,un[:,:,t+1]);cur=torch.stack((v//7,v%7),-1);out.append(cur)
 return torch.stack(out,-1).numpy()
def main():
 torch.set_num_threads(2);tr=dict(np.load(STORE/'contact_train.npz'));dev=dict(np.load(STORE/'contact_development.npz'))
 net=fit(examples(tr));torch.save(net.state_dict(),STORE/'contact_joint_residual.pt')
 gain=score(net,dev);train=score(net,tr)
 target=np.stack([stats(p,n) for p,n in zip(dev['paths'],dev['lengths'])])
 def measure(paths):return np.stack([np.mean([stats(p,n) for p in pp],0) for pp,n in zip(paths,dev['lengths'])])
 a=np.abs(measure(sample(None,dev))-target);b=np.abs(measure(sample(net,dev))-target)
 names=['alternation','both_ground','left','right','switches','early_ground','middle_ground','late_ground']
 result=dict(train_score_gain=ci(train),development_score_gain=ci(gain),discrepancy_change={k:ci(b[:,i]-a[:,i]) for i,k in enumerate(names)},
 sha256=sha(STORE/'contact_joint_residual.pt'),scope='Joint next-state normalized interaction, centered to exclude unary logits. Model-derived paths, 8 paired draws per source.')
 dump(STORE/'contact_joint_cases.json',dict(gain=gain,baseline_error=a.tolist(),repair_error=b.tolist()))
 dump(HERE/'results/contact_joint_development.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
