"""Separate geometry prior text, laterality, within- and between-motion variation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from cv_stats import ci
from diagnostics.components import text_encoder,encode
from models.foot_contact.geometry import load_support_geometry

@torch.inference_mode()
def main():
 device=seed_device();post=models(device,generator=False);cl=text_encoder(device)
 z=dict(np.load(STORE/'plans_64.npz'));rows=panel(64)
 arrays={k:[] for k in ('qm','qc','pm','pc')};invalid=[]
 rng=torch.Generator(device=device).manual_seed(SEED+77)
 for start in range(0,64,4):
  sl=slice(start,start+4);x=torch.tensor(z['x'][sl],device=device);l=torch.tensor(z['lengths'][sl],device=device)
  _,a,t,side=feet(x,l,torch.tensor(z['mean'],device=device),torch.tensor(z['std'],device=device))
  txt=encode(cl,[r['caption'] for r in rows[sl]],device).repeat_interleave(2,0)
  qm,qc=post.geometry_encoder(a,t,l.repeat_interleave(2),side);pm,pc=post.geometry_population(txt,side)
  for k,v in zip(arrays,(qm,qc,pm,pc)):arrays[k].append(v.cpu().numpy())
  draw=pm[None]+torch.einsum('bij,nbj->nbi',pc,torch.randn(128,*pm.shape,device=device,generator=rng))
  p=draw.reshape(128,-1,3,2)
  valid=torch.isfinite(p).all((-1,-2))&(p[:,:,0,0]<p[:,:,1,0])&(p[:,:,1,0]<p[:,:,2,0])&(p[:,:,:,1]<.3).all(-1)
  invalid.extend((~valid).float().mean(0).reshape(-1,2).mean(-1).cpu().tolist())
 arrays={k:np.concatenate(v).reshape(64,2,*v[0].shape[1:]) for k,v in arrays.items()}
 np.savez_compressed(STORE/'geometry_prior_controls.npz',**arrays)
 qm,qc,pm,pc=(arrays[k] for k in ('qm','qc','pm','pc'))
 def spread(mu,ch):
  return dict(between_mean_sd=float(np.sqrt(np.var(mu,axis=0).mean())),
   within_rms_sd=float(np.sqrt(np.square(ch).sum(-1).mean())))
 prompts=['A person stands on their left leg.','A person stands on their right leg.',
          'A person walks forward.','A person slides across the floor.']
 side=torch.arange(2,device=device).repeat(len(prompts))
 txt=encode(cl,prompts,device).repeat_interleave(2,0)
 m,c=post.geometry_population(txt,side);m=m.cpu().numpy().reshape(-1,2,6)
 cov=(c@c.transpose(-1,-2)).cpu().numpy().reshape(-1,2,6,6)
 contrasts={}
 for i,j in ((0,1),(2,3)):
  contrasts[prompts[i]+' minus '+prompts[j]]=dict(mean_l2_by_side=np.linalg.norm(m[i]-m[j],axis=-1).tolist(),
   covariance_frobenius_by_side=np.linalg.norm(cov[i]-cov[j],axis=(-1,-2)).tolist())
 result=dict(posterior=spread(qm,qc),prior=spread(pm,pc),prior_invalid=ci(invalid),
  paired_mean_l2=ci(np.linalg.norm(qm-pm,axis=-1).mean(-1).tolist()),
  prompt_contrasts=contrasts,scope='Across 64 held-out source motions, variation of posterior/prior means is separate from conditional covariance. Geometry coordinates are foot-local; validity uses only the weak ordering/height screen.')
 dump(HERE/'results'/'geometry_prior_controls.json',result)
 dump(STORE/'geometry_prior_controls_complete.json',dict(sources=64))
 print('geometry prior controls complete',flush=True)
if __name__=='__main__':main()
