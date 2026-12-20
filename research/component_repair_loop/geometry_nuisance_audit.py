"""Measure geometry-posterior sensitivity to anatomy-preserving interventions."""
from common import *
from models.foot_contact.geometry import support_point_positions
from models.AE import AE_models
from models.foot_contact.inference import feet_from_world_joints,recover_world_joints

@torch.inference_mode()
def main():
 d=device();post=baseline.models(d,generator=False);enc=post.geometry_encoder
 ae=AE_models['AE_Model'](input_width=67)
 ae.load_state_dict(torch.load(baseline.AE,map_location='cpu',weights_only=False)['ae'])
 ae.to(d).eval().requires_grad_(False)
 rows=read(HERE/'manifests/splits.json')['splits']['development']
 paths=torch.tensor(np.load(STORE/'contact_development.npz')['paths'],device=d).long()
 out={}
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);j,a,t,side=baseline.feet(x,l,m,sd)
  fl=l.repeat_interleave(2);q,c=enc(a,t,fl,side)
  z=ae.encode(x);rec=ae.decode_for_valid_lengths(z,l//4)
  rec=torch.nn.functional.pad(rec,(0,0,0,196-rec.shape[1]))
  jr=recover_world_joints(rec,l,m,sd);ar,tr,_=feet_from_world_joints(jr)
  ar=ar.reshape_as(a);tr=tr.reshape_as(t)
  angle=torch.tensor(.75,device=d)
  rot=torch.stack((torch.stack((angle.cos(),angle*0,angle.sin())),
   torch.tensor([0.,1.,0.],device=d),torch.stack((-angle.sin(),angle*0,angle.cos()))))
  shift=torch.tensor([2.,0.,-3.],device=d)
  up=torch.tensor([0.,.02,0.],device=d)
  variants={'translation':(a+shift,t+shift),'yaw':(a@rot.T,t@rot.T),
   'vertical_2cm':(a+up,t+up),'vertical_minus_2cm':(a-up,t-up),'AE':(ar,tr)}
  st=paths[start:start+len(rr)].reshape(-1,196)
  am=enc.anatomical_mean[side];ac=enc.anatomical_chol[side]
  def whiten(v):return torch.linalg.solve_triangular(ac,v[...,None],upper=False).squeeze(-1).norm(dim=-1)
  def fit_score(aa,tt,g):
   frame,edge=post.compatibility(aa,tt,g,fl)
   h=frame.gather(-1,st[...,None]).squeeze(-1)
   e=edge.gather(2,st[:,:-1,None,None].expand(-1,-1,1,7)).squeeze(2).gather(-1,st[:,1:,None]).squeeze(-1)
   v=torch.arange(196,device=d)[None]<fl[:,None]
   return ((h*v).sum(1)+(e*v[:,1:]).sum(1))/(2*fl-1)
  base_score=fit_score(a,t,q);fixed_score=fit_score(a,t,am)
  for name,(aa,tt) in variants.items():
   mu,ch=enc(aa,tt,fl,side)
   vals=dict(shift_anatomical_sd=whiten(mu-q),baseline_anatomical_distance=whiten(q-am),
    changed_anatomical_distance=whiten(mu-am),
    score_change_original=fit_score(a,t,mu)-base_score,
    score_change_intervened=fit_score(aa,tt,mu)-fit_score(aa,tt,q),
    baseline_vs_anatomy_score=base_score-fixed_score)
   for k,v in vals.items():out.setdefault(name,{}).setdefault(k,[]).extend(v.reshape(-1,2).mean(1).cpu().tolist())
 result={name:{k:ci(v) for k,v in vals.items()} for name,vals in out.items()}
 result['scope']='Rigid translation and yaw preserve anatomy. Vertical shifts change the ground reference unless the ground is shifted too. Scores use fixed model-derived paths and original physical factors, nats per observation. AE changes motion as well as geometry inference. Whitened distance is in SMPL anatomical covariance units.'
 dump(HERE/'results/geometry_nuisance_audit.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
