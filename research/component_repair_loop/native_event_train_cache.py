"""Cache matched native constructive-plan rollouts for isolated event fitting."""
from common import *
from generator import setup
from event_plan import install as event_install,features
from temporal_plan import ordered
from event_plan_feasible import plans
from torch.nn import functional as F
import argparse
MODES=('early','late','left','right')
@torch.inference_mode()
def main(split):
 torch.set_num_threads(2);d,model,post,ae=setup()
 rows=read(HERE/'manifests/splits.json')['splits']['train']
 rows=rows[160:192] if split=='train' else rows[192:208] if split=='calibration' else read(HERE/'manifests/splits.json')['splits']['development'][:24]
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 dw=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 folder=STORE/f'native_event_fit_cache_{split}';folder.mkdir(exist_ok=True)
 for start in range(0,len(rows),4):
  path=folder/f'{start:04d}.pt'
  if path.exists():continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  g,_=post.geometry_encoder(a,t,l.repeat_interleave(2),side);g=g.reshape(-1,2,6)
  states,target=plans(l,d);latents=[];fs=[];sts=[];hs=[]
  for mode in MODES:
   st=states[mode];torch.manual_seed(2026123200+start)
   with event_install(model,st,ew):
    lat=model.generate(['A person is on a level floor.']*len(rr),l//4,18,1,geometry=g.reshape(-1,12),
     contact_states=st[:,:,:4*int((l//4).max())]).transpose(1,2)
   nt=lat.shape[1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
   f=features(ordered(st[:,:,:4*nt],nt))
   lat=lat+(f@dw)*valid[...,None]
   latents.append(F.pad(lat,(0,0,0,49-nt)))
   fs.append(F.pad(f,(0,0,0,49-nt)))
   sts.append(st);hs.append(target[mode])
  torch.save(dict(x=torch.stack(latents,1).cpu(),f=torch.stack(fs,1).cpu(),
   states=torch.stack(sts,1).cpu(),target=torch.stack(hs,1).cpu(),geometry=g.cpu(),length=l.cpu(),
   ids=[r['source_id'] for r in rr]),path)
  print(split,start+len(rr),'/',len(rows),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['train','calibration','development']);main(p.parse_args().split)
