"""Cache actual native MAR outputs and masks without changing generation."""
from common import *
from generator import setup
from cv_stats import sample_chain
import types,argparse
from torch.nn import functional as F
STAGES=(0,4,8,12,16,17)
@torch.inference_mode()
def extract(split,commit=False):
 torch.set_num_threads(2);d,model,post,ae=setup()
 rows=read(HERE/'manifests/splits.json')['splits'][split][:(128 if split=='train' else 24)]
 folder=STORE/('native_'+('commit' if commit else 'context')+'_'+split);folder.mkdir(exist_ok=True)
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
  orig=model.forward_with_CFG;outputs=[];masks=[];calls=[0]
  def capture(self,latents,*args,**kw):
   out=orig(latents,*args,**kw);i=calls[0];calls[0]+=1
   n=out.shape[1];masks.append(F.pad(kw['mask'],(0,49-n)).cpu())
   if i in STAGES:outputs.append(F.pad(out,(0,0,0,49-n)).cpu())
   return out
  model.forward_with_CFG=types.MethodType(capture,model)
  try:
   torch.manual_seed(2026122300+start)
   model.generate([r['caption'] for r in rr],l//4,18,1,geometry=g.reshape(-1,12),
    contact_states=st[:,:,:4*int((l//4).max())])
  finally:model.forward_with_CFG=orig
  assert calls[0]==18 and len(outputs)==len(STAGES)
  chosen=[(masks[i] & ~masks[i+1]) if i<17 else masks[i] for i in STAGES] if commit else [masks[i] for i in STAGES]
  assert all(not (masks[i+1]&~masks[i]).any() for i in range(17))
  torch.save(dict(x=torch.stack(outputs,1),mask=torch.stack(chosen,1),length=l.cpu(),
   states=st.cpu(),geometry=g.reshape(-1,2,6).cpu(),ids=[r['source_id'] for r in rr]),dest)
  print(split,start+len(rr),'/',len(rows),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['train','development']);p.add_argument('--commit',action='store_true');a=p.parse_args();extract(a.split,a.commit)
