"""Measure frozen-readout feedback under native MAR using matched rollout seeds."""
from common import *
from generator import setup
from cv_stats import sample_chain
from physical_velocity_features import features
from torch.nn import functional as F
import types,argparse

@torch.inference_mode()
def extract(split):
 torch.set_num_threads(2);d,model,post,ae=setup()
 rows=read(HERE/'manifests/splits.json')['splits'][split][:(128 if split=='train' else 24)]
 w=torch.load(STORE/'native_commit_calibrated.pt',map_location=d,weights_only=True)['w']
 folder=STORE/f'native_feedback_v1_{split}';folder.mkdir(exist_ok=True)
 for start in range(0,len(rows),4):
  dest=folder/f'{start:04d}.pt'
  if dest.exists():continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d)
  _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  txt=model.encode_text([r['caption'] for r in rr]).repeat_interleave(2,0)
  g,_=post.geometry_encoder(a,t,fl,side)
  frame,vel=post.compatibility(a,t,g,fl);ini,edge=post.contact_prior(txt,g,side,196)
  rng=torch.Generator().manual_seed(2026122300+start)
  st=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,rng)[0].reshape(len(rr),2,196).to(d)
  gg=g.reshape(-1,2,6);b=len(rr)
  ff=torch.zeros(b,49,16,device=d);coverage=torch.zeros(b,49,device=d,dtype=torch.long)
  orig=model.forward_with_CFG;net=model.DiffMLPs.net;forward=net.forward
  prev=[None,None,None];current=[None];calls=[0]
  def commit(out,f,mask):
   nonlocal ff,coverage
   if not mask.any():return
   ff+=f*mask[...,None];coverage+=mask.long()
  def capture(self,latents,*args,**kw):
   mask=F.pad(kw['mask'],(0,49-kw['mask'].shape[1]))
   if prev[0] is not None:
    assert not (mask&~prev[1]).any()
    commit(prev[0],prev[2],prev[1]&~mask)
   def corrected(z,ts,c=None):
    pred=forward(z,ts,c=c)
    if not torch.all(ts==0):return pred
    n=latents.shape[1];full=latents.clone();full[kw['mask']]=pred
    full=F.pad(full,(0,0,0,49-n))
    f=features(ae,full,l,st,gg,m,sd);current[0]=f
    return pred+f[:,:n][kw['mask']]@w
   current[0]=None;net.forward=corrected
   try:out=orig(latents,*args,**kw)
   finally:net.forward=forward
   assert current[0] is not None
   prev[:]=[out,mask,current[0]];calls[0]+=1
   return out
  model.forward_with_CFG=types.MethodType(capture,model)
  try:
   torch.manual_seed(2026122300+start)
   lat=model.generate([r['caption'] for r in rr],l//4,18,1,geometry=g.reshape(-1,12),
    contact_states=st[:,:,:4*int((l//4).max())]).permute(0,2,1)
  finally:model.forward_with_CFG=orig;net.forward=forward
  commit(prev[0],prev[2],prev[1])
  valid=torch.arange(49,device=d)[None]<l[:,None]//4
  assert calls[0]==18 and torch.equal(coverage,valid.long())
  full=F.pad(lat,(0,0,0,49-lat.shape[1]))
  torch.save(dict(x=full.cpu(),features=ff.cpu(),valid=valid.cpu(),length=l.cpu(),
   states=st.cpu(),geometry=gg.cpu(),ids=[r['source_id'] for r in rr]),dest)
  print(split,start+b,'/',len(rows),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['train','development']);extract(p.parse_args().split)
