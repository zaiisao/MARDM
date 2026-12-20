"""Feed-forward committed-output readout with an unchanged native MAR context.

The native sample is the context stream. A separate output stream receives
the frozen readout at commitment. There is no sampling-time optimization.
"""
from common import *
from physical_velocity_features import features
from torch.nn import functional as F
import contextlib,types

@contextlib.contextmanager
def install(model,states,geometry,ae,mean,std,weights):
 original=model.forward_with_CFG;w=weights['w']
 pending=[None,None];delta=[None];count=[None]
 b=states.shape[0];dev=states.device
 delta[0]=torch.zeros(b,49,w.shape[-1],device=dev)
 count[0]=torch.zeros(b,49,device=dev,dtype=torch.long)
 def commit(out,mask):
  if not mask.any():return
  n=out.shape[1];full=F.pad(out,(0,0,0,49-n))
  f=features(ae,full,lens[0],states,geometry.reshape(b,2,6),mean,std)
  delta[0].add_((f@w)*mask[...,None]);count[0].add_(mask.long())
 lens=[None]
 def capture(self,latents,*args,**kw):
  if kw.get('cfg',1)!=1:raise ValueError('Output stream requires CFG=1')
  lens[0]=(~kw['padding_mask']).sum(1)*4
  mask=F.pad(kw['mask'],(0,49-kw['mask'].shape[1]))
  if pending[0] is not None:
   assert not (mask&~pending[1]).any()
   commit(pending[0],pending[1]&~mask)
  out=original(latents,*args,**kw);pending[:]=[out,mask]
  return out
 def finish(lat):
  assert pending[0] is not None
  commit(pending[0],pending[1]);pending[:]=[None,None]
  valid=torch.arange(49,device=dev)[None]<lens[0][:,None]//4
  assert torch.equal(count[0],valid.long())
  return lat+delta[0][:,:lat.shape[-1]].transpose(1,2)
 model.forward_with_CFG=types.MethodType(capture,model)
 try:yield finish
 finally:model.forward_with_CFG=original
