"""Localize a temporal plan correction to transitions, leaving steady states unchanged."""
from common import *
from temporal_plan import ordered
import contextlib,types
OFFSETS=(-2,-1,1,2)
def features(one):
 n=one.shape[-2];idx=torch.arange(n,device=one.device)
 return torch.cat([one[..., (idx+o).clamp(0,n-1),:]-one for o in OFFSETS],-1)
def get(split):
 z=dict(np.load(STORE/f'paired_local_{split}.npz'));h=dict(np.load(STORE/f'hidden_plan_{split}.npz'))
 st=torch.tensor(z['states']).reshape(-1,2,2,196)
 one=torch.stack([ordered(st[:,s],49) for s in (0,1)],1)
 f=features(one);x=(f[:,1]-f[:,0])[torch.tensor(z['mask']).bool()].double()
 assert len(x)==len(h['target'])
 return x,torch.tensor(h['target']-h['pred']).double(),h
def fit():
 x,y,_=get('train');scale=x.square().mean(0).sqrt().clamp_min(1e-6);a=x/scale
 w=torch.linalg.solve(a.T@a+torch.eye(a.shape[-1],dtype=a.dtype),a.T@y)/scale[:,None]
 torch.save(dict(w=w.float()),STORE/'event_plan.pt')
 x,y,h=get('development');pred=x@w
 rows=[float(((pred[h['groups']==i]-y[h['groups']==i]).square()-y[h['groups']==i].square()).mean()) for i in range(len(h['ids']))]
 out=dict(mse_change=ci(rows),sha256=sha(STORE/'event_plan.pt'),scope='High-pass ordered-state differences; constant-state neighborhoods have exactly zero correction.')
 dump(HERE/'results/event_plan_target.json',out);print(json.dumps(out))
@contextlib.contextmanager
def install(model,states,weights):
 original=model.forward_with_CFG;net=model.DiffMLPs.net;net_forward=net.forward;w=weights['w']
 ab=torch.as_tensor(model.DiffMLPs.gen_diffusion.alphas_cumprod,device=w.device,dtype=w.dtype)
 def wrapped(self,latents,*args,**kwargs):
  mask=kwargs['mask'];b,n=mask.shape
  corr=(features(ordered(states[:,:,:4*n],n))@w)[mask]
  def corrected(x,t,c):return net_forward(x,t,c=c)+torch.sqrt((1-ab[t]).clamp_min(0))[:,None]*corr
  net.forward=corrected
  try:return original(latents,*args,**kwargs)
  finally:net.forward=net_forward
 model.forward_with_CFG=types.MethodType(wrapped,model)
 try:yield
 finally:model.forward_with_CFG=original
if __name__=='__main__':fit()
