"""Opt-in, frozen physical-feature xstart readout for native CFG=1 sampling.

The readout is evaluated once at the selected DDPM step of each MAR pass. It uses
the current clean prediction and committed context. There is no inference
optimization, random draw or gradient calculation.
"""
from common import *
from physical_velocity_features import features
import contextlib,types
from torch.nn import functional as F

@contextlib.contextmanager
def install(model,states,geometry,ae,mean,std,weights,timestep=49):
 original=model.forward_with_CFG
 net=model.DiffMLPs.net
 forward=net.forward
 w=weights['w']
 def wrapped(self,latents,*args,**kw):
  mask=kw.get('mask')
  if mask is None or kw.get('cfg',1)!=1:
   raise ValueError('Physical readout requires masked native CFG=1')
  pad=kw['padding_mask'];b,n=mask.shape
  if n>49 or states.shape[0]!=b:raise ValueError('Unsupported sequence shape')
  lens=(~pad).sum(1)*4
  st=F.pad(states[:,:,:4*n],(0,196-min(states.shape[-1],4*n)))
  # State inputs can already be shorter than the current padded extent.
  if st.shape[-1]!=196:raise ValueError('Contact state extent mismatch')
  def corrected(x,t,c=None):
   pred=forward(x,t,c=c)
   if not torch.all(t==timestep):
    if torch.any(t==timestep):raise ValueError('Mixed diffusion timesteps')
    return pred
   full=latents.clone()
   full[mask]=pred
   full=F.pad(full,(0,0,0,49-n))
   ff=features(ae,full,lens,st,geometry.reshape(b,2,6),mean,std)
   return pred+(ff[:,:n][mask]@w)
  net.forward=corrected
  try:return original(latents,*args,**kw)
  finally:net.forward=forward
 model.forward_with_CFG=types.MethodType(wrapped,model)
 try:yield
 finally:model.forward_with_CFG=original
