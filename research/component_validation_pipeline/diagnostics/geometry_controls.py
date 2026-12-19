"""Adaptive ground-reference and geometry controls for prior/posterior disagreement."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from cv_stats import ci
from models.foot_contact.chain import chain_log_partition_forward
from diagnostics.components import text_encoder,encode

@torch.inference_mode()
def main():
 device=seed_device();post=models(device,generator=False);cl=text_encoder(device)
 z=dict(np.load(STORE/'plans_64.npz'));rows=panel(64);out=[]
 for start in range(0,64,4):
  sl=slice(start,start+4);x=torch.tensor(z['x'][sl],device=device);l=torch.tensor(z['lengths'][sl],device=device)
  j,a,t,side=feet(x,l,torch.tensor(z['mean'],device=device),torch.tensor(z['std'],device=device))
  fl=l.repeat_interleave(2);txt=encode(cl,[r['caption'] for r in rows[sl]],device).repeat_interleave(2,0)
  qm,qc=post.geometry_encoder(a,t,fl,side);pm,pc=post.geometry_population(txt,side)
  anatomical=torch.tensor(__import__('models.foot_contact.geometry',fromlist=['load_support_geometry']).load_support_geometry()['left']['mean'],device=device).float()
  right=torch.tensor(__import__('models.foot_contact.geometry',fromlist=['load_support_geometry']).load_support_geometry()['right']['mean'],device=device).float()
  anat=torch.stack((anatomical,right))[side]
  configs=[('posterior_mean',qm,a,t),('prior_mean',pm,a,t),('anatomical_mean',anat,a,t)]
  up=a.new_tensor([0.,.05,0.])
  configs += [('ground_plus_5cm',qm,a+up,t+up),('ground_minus_5cm',qm,a-up,t-up)]
  scores={}
  for name,g,aa,tt in configs:
   fr,ed=post.compatibility(aa,tt,g,fl);ini,tr=post.contact_prior(txt,g,side,aa.shape[1])
   scores[name]=(chain_log_partition_forward(ini,fr,tr+ed,fl)/fl).reshape(-1,2).mean(1)
  for i,r in enumerate(rows[sl]):
   out.append(dict(source=start+i,category=r['category'],**{k:float(v[i]) for k,v in scores.items()}))
 dump(STORE/'geometry_controls.json',out)
 summary={k:ci([r[k]-r['posterior_mean'] for r in out]) for k in out[0] if k not in ('source','category','posterior_mean')}
 dump(HERE/'results'/'geometry_controls.json',summary);print(summary,flush=True)
if __name__=='__main__':main()
