"""Opt-in frozen linear residual for native xstart predictions."""
from common import *
from temporal_plan import ordered
from event_plan import features as event_features
from physical_target_distill import feature
import contextlib,types
@contextlib.contextmanager
def install(model,states,weights):
 original=model.forward_with_CFG;net=model.DiffMLPs.net;net_forward=net.forward
 w=weights['w'];mu=weights['mu']
 ab=torch.as_tensor(model.DiffMLPs.gen_diffusion.alphas_cumprod,device=w.device,dtype=w.dtype)
 def wrapped(self,latents,*args,**kwargs):
  mask=kwargs['mask'];b,n=mask.shape
  padded=torch.nn.functional.pad(states,(0,196-states.shape[-1]))
  one=ordered(padded,49)
  f=torch.cat((one,event_features(one)),-1)[:,:n][mask]
  def corrected(x,t,c):
   pred=net_forward(x,t,c=c)
   return pred+torch.sqrt((1-ab[t]).clamp_min(0))[:,None]*(feature(pred,f,mu)@w)
  net.forward=corrected
  try:return original(latents,*args,**kwargs)
  finally:net.forward=net_forward
 model.forward_with_CFG=types.MethodType(wrapped,model)
 try:yield
 finally:model.forward_with_CFG=original
