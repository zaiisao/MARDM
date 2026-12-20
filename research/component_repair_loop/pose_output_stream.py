"""Feed-forward pose-conditioned readout on the separate native output stream."""
from common import *
from physical_velocity_features import features
from pose_physical_data import pose,expand
from torch.nn import functional as F
import contextlib,types

@contextlib.contextmanager
def install(model,states,geometry,ae,mean,std,weights,stats):
 original=model.forward_with_CFG;w=weights['w'];b=states.shape[0];dev=states.device
 ff=torch.zeros(b,49,16,device=dev);count=torch.zeros(b,49,device=dev,dtype=torch.long)
 pending=[None,None];lens=[None]
 def commit(out,mask):
  if not mask.any():return
  n=out.shape[1];full=F.pad(out,(0,0,0,49-n))
  f=features(ae,full,lens[0],states,geometry.reshape(b,2,6),mean,std)
  ff.add_(f*mask[...,None]);count.add_(mask.long())
 def capture(self,latents,*args,**kw):
  if kw.get('cfg',1)!=1:raise ValueError('Pose output stream requires CFG1')
  lens[0]=(~kw['padding_mask']).sum(1)*4
  mask=F.pad(kw['mask'],(0,49-kw['mask'].shape[1]))
  if pending[0] is not None:commit(pending[0],pending[1]&~mask)
  out=original(latents,*args,**kw);pending[:]=[out,mask];return out
 def finish(lat):
  commit(pending[0],pending[1])
  valid=torch.arange(49,device=dev)[None]<lens[0][:,None]//4
  assert torch.equal(count,valid.long())
  x=F.pad(lat.transpose(1,2),(0,0,0,49-lat.shape[-1]))
  cues=pose(ae,x,lens[0],mean,std)
  f=expand(ff,cues,stats['mean'],stats['std'])
  delta=(f@w)*valid[...,None]
  return lat+delta[:,:lat.shape[-1]].transpose(1,2)
 model.forward_with_CFG=types.MethodType(capture,model)
 try:yield finish
 finally:model.forward_with_CFG=original
