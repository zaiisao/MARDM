"""Verify cached event outputs against the native sampling path."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from generator import setup
from event_plan import install as event_install,features
from temporal_plan import ordered
from native_event_fit import load
from event_plan_feasible import plans

@torch.inference_mode()
def main():
 torch.set_num_threads(2);d,model,post,ae=setup()
 z=load('train',d,ae)
 rows=read(HERE/'manifests/splits.json')['splits']['train'][160:164]
 x,l,m,sd=baseline.tensors(rows,d);_,a,t,side=baseline.feet(x,l,m,sd)
 g,_=post.geometry_encoder(a,t,l.repeat_interleave(2),side);g=g.reshape(-1,2,6)
 st,_=plans(l,d);st=st['early']
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 dw=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 torch.manual_seed(2026123200)
 with event_install(model,st,ew):
  raw=model.generate(['A person is on a level floor.']*4,l//4,18,1,
   geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())]).transpose(1,2)
 nt=raw.shape[1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
 f=features(ordered(st[:,:,:4*nt],nt))
 native=raw+((f@(dw+nw))*valid[...,None])
 cached=z['x'][:4,0,:nt]+(z['f'][:4,0,:nt]@nw)*valid[...,None]
 err=float(((native-cached)*valid[...,None]).abs().max())
 out=dict(max_abs_error=err,device=str(d),sources=4,plan='early',
  expected='Cached x already includes decoded_event_fit; only native_event_calibrated is added.')
 dump(HERE/'results/native_event_cache_parity.json',out);print(json.dumps(out),flush=True)
 assert err<2e-4,err
if __name__=='__main__':main()
