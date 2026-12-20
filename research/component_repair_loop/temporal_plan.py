"""Fit a local temporal plan kernel to the native conditional contrast residual."""
from common import *
import contextlib,types
OFFSETS=(-2,-1,0,1,2)
def features(one):
 n=one.shape[-2];idx=torch.arange(n,device=one.device)
 return torch.cat([one[..., (idx+o).clamp(0,n-1),:] for o in OFFSETS],-1)
def ordered(st,nt):
 return torch.nn.functional.one_hot(st.reshape(-1,2,nt,4),7).permute(0,2,1,3,4).reshape(-1,nt,56).float()
def fit():
 z=dict(np.load(STORE/'paired_local_train.npz'));h=dict(np.load(STORE/'hidden_plan_train.npz'))
 st=torch.tensor(z['states']).reshape(-1,2,2,196)
 one=torch.stack([ordered(st[:,s],49) for s in (0,1)],1)
 mask=torch.tensor(z['mask']).bool();feat=features(one)
 x=(feat[:,1]-feat[:,0])[mask].double()
 assert len(x)==len(h['target'])
 y=torch.tensor(h['target']-h['pred']).double()
 scale=x.square().mean(0).sqrt().clamp_min(1e-6);a=x/scale
 w=torch.linalg.solve(a.T@a+torch.eye(a.shape[-1],dtype=a.dtype),a.T@y)/scale[:,None]
 center=feat[mask[:,None,:].expand(-1,2,-1)].mean(0)
 torch.save(dict(w=w.float(),center=center),STORE/'temporal_plan.pt')
 dump(STORE/'temporal_plan_fit.json',dict(offsets=OFFSETS,sha256=sha(STORE/'temporal_plan.pt')))
 z=dict(np.load(STORE/'paired_local_development.npz'));h=dict(np.load(STORE/'hidden_plan_development.npz'))
 st=torch.tensor(z['states']).reshape(-1,2,2,196)
 f=features(torch.stack([ordered(st[:,s],49) for s in (0,1)],1))
 xx=(f[:,1]-f[:,0])[torch.tensor(z['mask']).bool()].double()
 y=torch.tensor(h['target']).double();p=torch.tensor(h['pred']).double();v=p+xx@w
 delta=[float(((v[h['groups']==i]-y[h['groups']==i]).square()-(p[h['groups']==i]-y[h['groups']==i]).square()).mean()) for i in range(len(h['ids']))]
 out=dict(development_mse_change=ci(delta),sha256=sha(STORE/'temporal_plan.pt'),
  scope='Same-input t49 native contrast residual, local state offsets -2 through +2 tokens. Development only.')
 dump(HERE/'results/temporal_plan_target.json',out);print(json.dumps(out))
@contextlib.contextmanager
def install(model,states,weights):
 original=model.forward_with_CFG;net=model.DiffMLPs.net;net_forward=net.forward
 w=weights['w'];center=weights['center']
 ab=torch.as_tensor(model.DiffMLPs.gen_diffusion.alphas_cumprod,device=w.device,dtype=w.dtype)
 def wrapped(self,latents,*args,**kwargs):
  mask=kwargs['mask'];b,n=mask.shape
  corr=((features(ordered(states[:,:,:4*n],n))-center)@w)[mask]
  def corrected(x,t,c):return net_forward(x,t,c=c)+torch.sqrt((1-ab[t]).clamp_min(0))[:,None]*corr
  net.forward=corrected
  try:return original(latents,*args,**kwargs)
  finally:net.forward=net_forward
 model.forward_with_CFG=types.MethodType(wrapped,model)
 try:yield
 finally:model.forward_with_CFG=original
if __name__=='__main__':fit()
