"""A direct ordered-state residual for the native xstart head.

Fit only the conditional difference left unexplained by the frozen denoiser.
The native transformer, diffusion process, and decoder remain frozen.
"""
from common import *
import contextlib,types
def fit():
 z=dict(np.load(STORE/'hidden_plan_train.npz'))
 x=torch.tensor(z['raw']).double();y=torch.tensor(z['target']-z['pred']).double()
 scale=x.square().mean(0).sqrt().clamp_min(1e-6);a=x/scale
 w=torch.linalg.solve(a.T@a+torch.eye(a.shape[-1],dtype=a.dtype),a.T@y)/scale[:,None]
 data=dict(np.load(STORE/'paired_local_train.npz'))
 st=torch.tensor(data['states']).reshape(-1,2,2,49,4)
 one=torch.nn.functional.one_hot(st,7).permute(0,1,3,2,4,5).reshape(-1,2,49,56).float()
 mask=torch.tensor(data['mask']).bool()
 center=one[mask[:,None,:].expand(-1,2,-1)].mean(0)
 torch.save(dict(w=w.float(),center=center),STORE/'direct_plan_residual.pt')
 dump(STORE/'direct_plan_fit.json',dict(method='Ridge 1 on RMS-scaled raw plan differences versus native residual at shared t49',
  gate='sqrt(1-alpha_bar_t) reduces residual when noisy latent is informative',sha256=sha(STORE/'direct_plan_residual.pt')))
def assess():
 tr=dict(np.load(STORE/'hidden_plan_development.npz'));v=torch.load(STORE/'direct_plan_residual.pt',weights_only=True)
 x=torch.tensor(tr['raw']);target=torch.tensor(tr['target']);base=torch.tensor(tr['pred'])
 pred=base+x@v['w'];rows=[]
 for i in range(len(tr['ids'])):
  ix=tr['groups']==i
  rows.append(float(((pred[ix]-target[ix]).square()-(base[ix]-target[ix]).square()).mean()))
 result=dict(paired_mse_change=ci(rows),scope='Shared t49 contrast, development source bootstrap. No native generation claim.')
 dump(HERE/'results/direct_plan_target.json',result);print(json.dumps(result))
@contextlib.contextmanager
def install(model,states,weights):
 original=model.forward_with_CFG
 net=model.DiffMLPs.net;net_forward=net.forward
 w=weights['w'];center=weights['center']
 ab=torch.as_tensor(model.DiffMLPs.gen_diffusion.alphas_cumprod,device=w.device,dtype=w.dtype)
 def wrapped(self,latents,*args,**kwargs):
  mask=kwargs['mask'];b,n=mask.shape
  one=torch.nn.functional.one_hot(states[:,:,:4*n],7).reshape(b,2,n,4,7).permute(0,2,1,3,4).reshape(b,n,56).float()
  corr=((one-center)@w)[mask]
  def corrected(x,t,c):
   return net_forward(x,t,c=c)+torch.sqrt((1-ab[t]).clamp_min(0))[:,None]*corr
  net.forward=corrected
  try:return original(latents,*args,**kwargs)
  finally:net.forward=net_forward
 model.forward_with_CFG=types.MethodType(wrapped,model)
 try:yield
 finally:model.forward_with_CFG=original
if __name__=='__main__':
 fit();assess()
