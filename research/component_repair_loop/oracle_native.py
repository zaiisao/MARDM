"""Verify the native MAR/DDPM contract with screened, known latent targets."""
from common import *
from generator import setup
from physical import observations
from diagnostics.motion_metrics import metrics
import types,argparse
@torch.inference_mode()
def main(split):
 d,model,_,ae=setup()
 z=dict(np.load(STORE/f'paired_local_{split}.npz'))
 rows=read(HERE/'manifests/splits.json')['splits'][split]
 sc=read(baseline.STORE/'scales_64.json')
 records=[]
 for start in range(0,len(z['indices']),4):
  ix=np.arange(start,min(start+4,len(z['indices'])))
  l=torch.tensor(z['lengths'][ix],device=d);nt=int((l//4).max())
  g=torch.tensor(z['geometry'][ix],device=d).reshape(-1,12)
  st=torch.tensor(z['states'][ix],device=d)
  target=torch.tensor(z['targets'][ix],device=d)[:,:,:nt].reshape(-1,nt,512)
  lens=l.repeat_interleave(2);gg=g.repeat_interleave(2,0)
  ss=st.reshape(-1,2,196)
  caps=[rows[int(z['indices'][i])]['caption'] for i in ix for _ in range(2)]
  def oracle(self,latents,cond_vector,padding_mask,cfg=1,mask=None,**kwargs):
   y=target[mask]
   def denoise(x,t,**kw):return y
   sampled=self.DiffMLPs.gen_diffusion.p_sample_loop(denoise,y.shape,
      noise=torch.randn_like(y),clip_denoised=False,device=d,progress=False)
   out=latents.clone();out[mask]=sampled;return out
  original=model.forward_with_CFG
  model.forward_with_CFG=types.MethodType(oracle,model)
  try:
   torch.manual_seed(2026122200+start)
   pred=model.generate(caps,lens//4,18,1,geometry=gg,
    contact_states=ss[:,:,:4*nt]).permute(0,2,1)
  finally:model.forward_with_CFG=original
  valid=torch.arange(nt,device=d)[None]<lens[:,None]//4
  err=(pred-target).abs().amax(-1)
  def decode(v):
   y=ae.decode_for_valid_lengths(v.permute(0,2,1),lens//4)
   return torch.nn.functional.pad(y,(0,0,0,196-y.shape[1])).cpu()
  yp,yt=decode(pred),decode(target)
  rr=[rows[int(z['indices'][i])] for i in ix for _ in range(2)]
  _,lens2,m,sd=baseline.tensors(rr,'cpu')
  _,mov=observations(yp,lens2,m,sd,gg.reshape(-1,2,6).cpu(),ss.cpu(),sc)
  for j,i in enumerate(ix):
   v=valid[2*j:2*j+2];e=err[2*j:2*j+2][v]
   records.append(dict(id=rows[int(z['indices'][i])]['source_id'],latent_max_error=float(e.max()),
     decoded_max_error=float((yp[2*j:2*j+2]-yt[2*j:2*j+2]).abs().max()),
     stick_cm_s=[mov[2*j+k]['stick_cm_s'] for k in range(2)]))
 out=dict(split=split,n=len(records),max_latent_error=max(r['latent_max_error'] for r in records),
  max_decoded_error=max(r['decoded_max_error'] for r in records),
  stick_cm_s=ci([np.mean([v for v in r['stick_cm_s'] if v is not None]) for r in records if any(v is not None for v in r['stick_cm_s'])]),
  scope='Oracle target injection through actual 18-pass MAR and 50-step native DDPM. Target is provided, not learned. Screened synthetic retiming pairs only.')
 dump(STORE/f'oracle_native_{split}_cases.json',records);dump(HERE/f'results/oracle_native_{split}.json',out)
 print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['train','development']);main(p.parse_args().split)
