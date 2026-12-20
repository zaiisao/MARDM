"""Cache native committed outputs under the accepted event adapter and plans."""
from common import *
from generator import setup
from event_plan import install as event_install
from event_plan_feasible import plans
from physical_velocity_features import features
from torch.nn import functional as F
import types,argparse

@torch.inference_mode()
def main(split):
 torch.set_num_threads(2);d,model,post,ae=setup()
 allrows=read(HERE/'manifests/splits.json')['splits']['train']
 rows=allrows[:128] if split=='train' else allrows[128:160] if split=='calibration' else read(HERE/'manifests/splits.json')['splits']['development'][:24]
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 folder=STORE/f'event_commit_features_{split}';folder.mkdir(exist_ok=True)
 for start in range(0,len(rows),4):
  dest=folder/f'{start:04d}.pt'
  if dest.exists():continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d)
  _,a,t,side=baseline.feet(x,l,m,sd);g,_=post.geometry_encoder(a,t,l.repeat_interleave(2),side)
  ps,_=plans(l,d);modes=('early','late','left','right')
  st=torch.stack([ps[modes[(start+i)%4]][i] for i in range(len(rr))])
  gg=g.reshape(-1,2,6);b=len(rr)
  ff=torch.zeros(b,49,16,device=d);coverage=torch.zeros(b,49,device=d,dtype=torch.long)
  with event_install(model,st,ew):
   orig=model.forward_with_CFG;prev=[None,None];calls=[0]
   def commit(out,mask):
    nonlocal ff,coverage
    if not mask.any():return
    n=out.shape[1];full=F.pad(out,(0,0,0,49-n))
    f=features(ae,full,l,st,gg,m,sd)
    ff+=f*mask[...,None];coverage+=mask.long()
   def capture(self,latents,*args,**kw):
    mask=F.pad(kw['mask'],(0,49-kw['mask'].shape[1]))
    if prev[0] is not None:
     assert not (mask&~prev[1]).any()
     commit(prev[0],prev[1]&~mask)
    out=orig(latents,*args,**kw);prev[:]=[out,mask];calls[0]+=1
    return out
   model.forward_with_CFG=types.MethodType(capture,model)
   try:
    torch.manual_seed(2026122800+start)
    lat=model.generate(['A person is on a level floor.']*b,l//4,18,1,geometry=g.reshape(-1,12),
     contact_states=st[:,:,:4*int((l//4).max())]).permute(0,2,1)
   finally:model.forward_with_CFG=orig
   commit(prev[0],prev[1])
  valid=torch.arange(49,device=d)[None]<l[:,None]//4
  assert calls[0]==18 and torch.equal(coverage,valid.long())
  full=F.pad(lat,(0,0,0,49-lat.shape[1]))
  torch.save(dict(x=full.cpu(),features=ff.cpu(),valid=valid.cpu(),length=l.cpu(),states=st.cpu(),
   geometry=gg.cpu(),ids=[r['source_id'] for r in rr]),dest)
  print(split,start+b,'/',len(rows),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['train','calibration','development']);main(p.parse_args().split)
