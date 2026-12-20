"""Expand the native-head training panel without changing held-out gates."""
from common import *
from generator import setup
from native_head_capture import capture
from event_plan import install as event_install,features as event_features
from temporal_plan import ordered
from native_event_physical_features import features as physical_features
from event_plan_feasible import plans
from native_head_fit import load_h
from native_oracle_scale import load_z
import argparse,types

@torch.inference_mode()
def capture_extra(shard):
 torch.set_num_threads(2);d,model,post,ae=setup()
 rows=read(HERE/'manifests/splits.json')['splits']['train'][304:688]
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 dw=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 fw=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 folder=STORE/'native_head_extra';folder.mkdir(exist_ok=True)
 for start in range(shard*4,len(rows),8):
  path=folder/f'{start:04d}.pt'
  if path.exists():continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  g,_=post.geometry_encoder(a,t,l.repeat_interleave(2),side);g=g.reshape(-1,2,6)
  states,target=plans(l,d);xs=[];hs=[];ss=[];ts=[];fs=[];par=[]
  for mode,st in states.items():
   torch.manual_seed(2026124100+start)
   with capture(model,len(rr),d) as cap:
    with event_install(model,st,ew):
     lat=model.generate(['A person is on a level floor.']*len(rr),l//4,18,1,
      geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())]).transpose(1,2)
   nt=lat.shape[1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
   f=event_features(ordered(st[:,:,:4*nt],nt))
   lat=lat+((f@(dw+nw))*valid[...,None])
   full=torch.nn.functional.pad(lat,(0,0,0,49-nt))
   pf=physical_features(ae,full,l,st,g,m,sd)
   full=full+((pf@fw)*(torch.arange(49,device=d)[None]<l[:,None]//4)[...,None])
   xs.append(full);hs.append(cap['h']);ss.append(st);ts.append(target[mode])
   fs.append(torch.nn.functional.pad(f,(0,0,0,49-nt)))
  torch.save(dict(x=torch.stack(xs,1).cpu(),h=torch.stack(hs,1).cpu(),
   states=torch.stack(ss,1).cpu(),target=torch.stack(ts,1).cpu(),f=torch.stack(fs,1).cpu(),
   geometry=g.cpu(),length=l.cpu(),ids=[r['source_id'] for r in rr]),path)
  print('extra',start,flush=True)

def load_extra():
 d=device();z=load_z();h,ids,_=load_h('train',d);assert ids==z['ids']
 files=sorted((STORE/'native_head_extra').glob('*.pt'));assert len(files)==96
 parts=[torch.load(p,map_location='cpu',weights_only=True) for p in files]
 for k in ('x','states','target','f','geometry','length'):
  z[k]=torch.cat((z[k],torch.cat([p[k] for p in parts]).to(d)))
 h=torch.cat((h,torch.cat([p['h'] for p in parts]).to(d)))
 z['ids'] += [i for p in parts for i in p['ids']]
 assert len(z['ids'])==len(set(z['ids']))==512
 return z,h

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--shard',type=int,choices=[0,1],required=True)
 capture_extra(p.parse_args().shard)
