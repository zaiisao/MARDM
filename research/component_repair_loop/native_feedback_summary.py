"""Separate frozen-rollout readout effects from changed MAR-context feedback."""
from common import *
from physical_target_projected import decoder
from physical_direct import observe,NON
import argparse

@torch.inference_mode()
def main(split):
 torch.set_num_threads(2);dev=device();ae=decoder().to(dev)
 w=torch.load(STORE/'native_commit_calibrated.pt',map_location=dev,weights_only=True)['w']
 m=torch.tensor(np.load(DATA/'Mean.npy'),device=dev).float()
 sd=torch.tensor(np.load(DATA/'Std.npy'),device=dev).float()
 base=sorted((STORE/f'native_commit_features_{split}').glob('*.pt'))
 new=sorted((STORE/f'native_feedback_v1_{split}').glob('*.pt'))
 assert len(base)==len(new)==(32 if split=='train' else 6)
 rows=[]
 for bp,npth in zip(base,new):
  b=torch.load(bp,map_location=dev,weights_only=True);n=torch.load(npth,map_location=dev,weights_only=True)
  assert b['ids']==n['ids'] and torch.equal(b['states'],n['states']) and torch.allclose(b['geometry'],n['geometry'])
  x=b['x'];f=b['features'];l=b['length'];st=b['states'];g=b['geometry'];valid=b['valid']
  pred=x+(f@w)*valid[...,None]
  actual=n['x'];pre=actual-(n['features']@w)*valid[...,None]
  s0,j0,t0,sw0,has,b0=observe(ae,x,l,st,g,m,sd)
  def values(z):
   s,j,tr,sw,_,bone=observe(ae,z,l,st,g,m,sd)
   fr=torch.arange(196,device=dev)[None]<l[:,None]
   def rms(v):return (((v.square().mean(tuple(range(2,v.ndim)))*fr).sum(-1)/l)+1e-12).sqrt()
   return s,tr,sw,rms(j[:,:,0:1]-j0[:,:,0:1]),rms(j[:,:,NON]-j0[:,:,NON]),((bone-b0).abs()*fr[...,None]).amax((1,2))
  sp,tp,wp,rp,np_,bp_=values(pred);sa,ta,wa,ra,na,ba=values(actual)
  direct=(pred-x)*valid[...,None];feedback=(pre-x)*valid[...,None]
  def norm(v):return v.square().sum((1,2)).sqrt()
  for i,sid in enumerate(b['ids']):
   if not has[i]:continue
   rows.append(dict(id=sid,offline=float(1-(sp[i]/s0[i]).clamp_min(0).sqrt()),
    native=float(1-(sa[i]/s0[i]).clamp_min(0).sqrt()),
    feedback_over_direct=float(norm(feedback)[i]/norm(direct)[i].clamp_min(1e-8)),
    feedback_latent=float(norm(feedback)[i]),direct_latent=float(norm(direct)[i]),
    root_offline=float(rp[i]),root_native=float(ra[i]),noncontact_offline=float(np_[i]),
    noncontact_native=float(na[i]),bone_offline=float(bp_[i]),bone_native=float(ba[i]),
    travel_margin=float(ta[i]-.9*t0[i]),swing_margin=float(wa[i]-.9*sw0[i])))
 out={k:ci([r[k] for r in rows]) for k in rows[0] if k!='id'}
 out['paired_native_minus_offline']=ci([r['native']-r['offline'] for r in rows])
 out['scope']='Paired native MAR rollouts. Feedback is the difference in pre-readout committed latents from the unmodified baseline; cached feature changes also contribute to the native/offline gap.'
 dump(STORE/f'native_feedback_v1_{split}_cases.json',rows)
 dump(HERE/f'results/native_feedback_v1_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['train','development']);main(p.parse_args().split)
