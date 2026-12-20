"""Capture native final-step denoiser activations at committed MAR tokens."""
from common import *
from generator import setup
from event_plan import install as event_install,features as event_features
from temporal_plan import ordered
from native_event_physical_features import features as physical_features
from native_oracle_scale import load_z
from native_absolute_event_fit import prepare
from physical_target_projected import decoder
import contextlib,types,argparse

@contextlib.contextmanager
def capture(model,b,device):
 net=model.DiffMLPs.net;nf=net.forward;cfg=model.forward_with_CFG
 store={'h':None,'mask':None,'pending':None,'last':None}
 def nfwrap(x,t,c):
  if bool((t==0).all()):
   vals=[]
   hook=net.final_layer.linear.register_forward_pre_hook(lambda mod,args:vals.append(args[0].detach().clone()))
   try:out=nf(x,t,c=c)
   finally:hook.remove()
   assert len(vals)==1
   store['last']=vals[0]
   return out
  return nf(x,t,c=c)
 def commit():
  if store['pending'] is None:return
  h,mask=store['pending']
  if store['h'] is None:store['h']=torch.zeros(b,49,h.shape[-1],device=device)
  store['h'][mask]=h[mask]
 def cfgwrap(self,latents,*args,**kw):
  mask=kw['mask'];full=torch.nn.functional.pad(mask,(0,49-mask.shape[1]))
  if store['pending'] is not None:
   oldh,oldmask=store['pending'];take=oldmask&~full
   if take.any():
    if store['h'] is None:store['h']=torch.zeros(b,49,oldh.shape[-1],device=device)
    store['h'][take]=oldh[take]
  store['last']=None
  out=cfg(latents,*args,**kw)
  assert store['last'] is not None
  h=torch.zeros(b,49,store['last'].shape[-1],device=device);h[full]=store['last']
  store['pending']=(h,full)
  return out
 net.forward=nfwrap;model.forward_with_CFG=types.MethodType(cfgwrap,model)
 try:
  yield store
  commit()
 finally:net.forward=nf;model.forward_with_CFG=cfg

@torch.inference_mode()
def main(split,shard):
 torch.set_num_threads(2);d,model,post,ae=setup()
 z=load_z() if split=='train' else prepare(split,d,ae)
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 dw=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 fw=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 folder=STORE/f'native_head_capture_{split}';folder.mkdir(exist_ok=True)
 n=len(z['x'])
 for start in (range(0,n,4) if shard==2 else range(shard*4,n,8)):
  path=folder/f'{start:04d}.pt'
  if path.exists():continue
  ix=slice(start,min(start+4,n));l=z['length'][ix];g=z['geometry'][ix];st=z['states'][ix]
  b=len(l);m,sd=z['m'],z['sd'];hs=[];errors=[]
  seed=(2026123500+start-32 if split=='train' and start>=32 else 2026123200+start)
  for k in range(4):
   torch.manual_seed(seed)
   with capture(model,b,d) as cap:
    with event_install(model,st[:,k],ew):
     lat=model.generate(['A person is on a level floor.']*b,l//4,18,1,geometry=g.reshape(-1,12),
      contact_states=st[:,k,:,:4*int((l//4).max())]).transpose(1,2)
   nt=lat.shape[1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
   ef=event_features(ordered(st[:,k,:,:4*nt],nt))
   lat=lat+(ef@(dw+nw))*valid[...,None]
   full=torch.nn.functional.pad(lat,(0,0,0,49-nt))
   pf=physical_features(ae,full,l,st[:,k],g,m,sd)
   full=full+(pf@fw)*(torch.arange(49,device=d)[None]<l[:,None]//4)[...,None]
   valid=torch.arange(49,device=d)[None,:,None]<l[:,None,None]//4
   err=float(((full-z['x'][ix,k]).abs()*valid).max());errors.append(err)
   hs.append(cap['h'].clone())
  if max(errors)>2e-4:raise RuntimeError(f'Valid-token cache parity failed {split} {start}: {errors}')
  torch.save(dict(h=torch.stack(hs,1).cpu(),parity=errors,ids=z['ids'][start:start+b]),path)
  print(split,start,'parity',max(errors),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['train','calibration','development'])
 p.add_argument('--shard',type=int,choices=[0,1,2],default=2);v=p.parse_args();main(v.split,v.shard)
