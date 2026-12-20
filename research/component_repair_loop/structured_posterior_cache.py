"""Collect matched native training outputs under actual captions and posterior paths."""
from common import *
from generator import setup
from event_plan import install as event_install,features as event_features
from temporal_plan import ordered
from native_event_physical_features import features as physical_features
from cv_stats import sample_chain
import argparse

@torch.inference_mode()
def main(shard):
 torch.set_num_threads(2);d,model,post,ae=setup()
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 dw=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 fw=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 rows=read(HERE/'manifests/splits.json')['splits']['train'][688:944]
 folder=STORE/'structured_posterior_train';folder.mkdir(exist_ok=True)
 for start in range(shard*4,len(rows),8):
  path=folder/f'{start:04d}.pt'
  if path.exists():continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  g,_=post.geometry_encoder(a,t,fl,side);gc=g.reshape(-1,2,6)
  frame,vel=post.compatibility(a,t,g,fl);txt=model.encode_text(caps).repeat_interleave(2,0)
  ini,edge=post.contact_prior(txt,g,side,196)
  st=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,
   torch.Generator().manual_seed(2026124500+start))[0].reshape(len(rr),2,196).to(d)
  torch.manual_seed(2026124501+start)
  with event_install(model,st,ew):
   lat=model.generate(caps,l//4,18,1,geometry=g.reshape(-1,12),
    contact_states=st[:,:,:4*int((l//4).max())]).transpose(1,2)
  nt=lat.shape[1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
  ef=event_features(ordered(st[:,:,:4*nt],nt))
  full=torch.nn.functional.pad(lat+((ef@(dw+nw))*valid[...,None]),(0,0,0,49-nt))
  pf=physical_features(ae,full,l,st,gc,m,sd)
  full=full+((pf@fw)*(torch.arange(49,device=d)[None]<l[:,None]//4)[...,None])
  torch.save(dict(x=full.cpu(),f=torch.nn.functional.pad(ef,(0,0,0,49-nt)).cpu(),
   states=st.cpu(),geometry=gc.cpu(),length=l.cpu(),ids=[r['source_id'] for r in rr]),path)
  print('posterior train',start,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--shard',type=int,choices=[0,1],required=True);main(p.parse_args().shard)
