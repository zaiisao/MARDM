"""Context-dependent event residual using native xstart features."""
from common import *
from generator import setup
from paired_local import CFG
from temporal_plan import ordered
from event_plan import features
import contextlib,types
@torch.inference_mode()
def extract(split):
 dest=STORE/f'contextual_native_{split}.npz'
 if dest.exists():return
 d,model,_,_=setup();z=dict(np.load(STORE/f'paired_local_{split}.npz'))
 rows=read(HERE/'manifests/splits.json')['splits'][split];diff=model.DiffMLPs.train_diffusion
 preds=[]
 for start in range(0,len(z['indices']),4):
  ix=np.arange(start,min(start+4,len(z['indices'])));l=torch.tensor(z['lengths'][ix],device=d);nt=int((l//4).max())
  ctx=torch.tensor(z['context'][ix],device=d)[:,:nt];mask=torch.tensor(z['mask'][ix],device=d)[:,:nt]
  y=torch.tensor(z['targets'][ix],device=d)[:,:,:nt];g=torch.tensor(z['geometry'][ix],device=d)
  st=torch.tensor(z['states'][ix],device=d)[:,:,:,:4*nt];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
  caps=[rows[int(z['indices'][i])]['caption'] for i in ix]
  inp=torch.where(mask[...,None],model.mask_latent.expand_as(ctx),ctx).repeat_interleave(2,0);vm=valid.repeat_interleave(2,0)
  ct=model.contact_tokens(g.repeat_interleave(2,0).reshape(-1,12),st.reshape(-1,2,4*nt),~vm)
  h=model.forward(inp,model.encode_text([c for c in caps for _ in range(2)]),~vm,contact=ct)
  h=h.reshape(len(ix),2,nt,-1).permute(0,2,1,3)[mask];yy=y.permute(0,2,1,3)[mask]
  torch.manual_seed(CFG['seed']+start);ts=torch.full((len(yy),),49,device=d,dtype=torch.long)
  noisy=diff.q_sample(yy.mean(1),ts,noise=torch.randn_like(yy[:,0]))
  preds.append(torch.stack([model.DiffMLPs.net(noisy,ts,c=h[:,s]) for s in (0,1)],1).cpu())
 np.savez_compressed(dest,pred=torch.cat(preds).numpy());print(split,'extracted',flush=True)
def raw(split):
 z=dict(np.load(STORE/f'paired_local_{split}.npz'));h=dict(np.load(STORE/f'hidden_plan_{split}.npz'))
 p=torch.tensor(np.load(STORE/f'contextual_native_{split}.npz')['pred'])
 st=torch.tensor(z['states']).reshape(-1,2,2,196)
 one=torch.stack([ordered(st[:,s],49) for s in (0,1)],1)
 f=features(one).permute(0,2,1,3)[torch.tensor(z['mask']).bool()]
 y=torch.tensor(z['targets']).permute(0,2,1,3)[torch.tensor(z['mask']).bool()]
 return f,p,y,h['groups'],h['ids']
def expand(f,p,mu,basis,scale):
 v=((p-mu)@basis)/scale
 return torch.cat([f,(f[...,None]*v[...,None,:]).flatten(-2)],dim=-1)
def fit():
 f,p,y,_,_=raw('train');mid=p.mean(1);mu=mid.mean(0)
 _,_,v=torch.pca_lowrank(mid-mu,q=8,center=False,niter=3);basis=v[:,:4]
 scale=((mid-mu)@basis).square().mean(0).sqrt().clamp_min(1e-6)
 x=expand(f,p,mu,basis,scale);dx=(x[:,1]-x[:,0]).double();dy=((y[:,1]-y[:,0])-(p[:,1]-p[:,0])).double()
 rms=dx.square().mean(0).sqrt().clamp_min(1e-6);a=dx/rms
 w=torch.linalg.solve(a.T@a+torch.eye(a.shape[-1],dtype=a.dtype),a.T@dy)/rms[:,None]
 torch.save(dict(w=w.float(),mu=mu,basis=basis,scale=scale),STORE/'contextual_plan.pt')
 f,p,y,groups,ids=raw('development');xx=expand(f,p,mu,basis,scale);pred=p+xx@w.float()
 rows=[float((((pred[:,1]-pred[:,0])-(y[:,1]-y[:,0])).square()-((p[:,1]-p[:,0])-(y[:,1]-y[:,0])).square())[groups==i].mean()) for i in range(len(ids))]
 out=dict(mse_change=ci(rows),sha256=sha(STORE/'contextual_plan.pt'),scope='Four native xstart principal components modulate high-pass ordered state features; shared t49 contrast.')
 dump(HERE/'results/contextual_plan_target.json',out);print(json.dumps(out),flush=True)
@contextlib.contextmanager
def install(model,states,weights):
 original=model.forward_with_CFG;net=model.DiffMLPs.net;net_forward=net.forward
 w=weights['w'];mu=weights['mu'];basis=weights['basis'];scale=weights['scale']
 ab=torch.as_tensor(model.DiffMLPs.gen_diffusion.alphas_cumprod,device=w.device,dtype=w.dtype)
 def wrapped(self,latents,*args,**kwargs):
  mask=kwargs['mask'];b,n=mask.shape;f=features(ordered(states[:,:,:4*n],n))[mask]
  def corrected(x,t,c):
   pred=net_forward(x,t,c=c);v=((pred-mu)@basis)/scale
   xx=torch.cat((f,(f[...,None]*v[:,None,:]).flatten(-2)),-1)
   return pred+torch.sqrt((1-ab[t]).clamp_min(0))[:,None]*(xx@w)
  net.forward=corrected
  try:return original(latents,*args,**kwargs)
  finally:net.forward=net_forward
 model.forward_with_CFG=types.MethodType(wrapped,model)
 try:yield
 finally:model.forward_with_CFG=original
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','fit']);p.add_argument('--split',default='train');a=p.parse_args()
 extract(a.split) if a.stage=='extract' else fit()
