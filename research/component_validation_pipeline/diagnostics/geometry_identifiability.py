"""Synthetic support-contact measurements with known anatomy and identifiable offsets."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from cv_stats import ci
from models.foot_contact.geometry import load_support_geometry,foot_frame,support_point_positions

@torch.inference_mode()
def main():
 device=seed_device();seed(SEED+902);post=models(device,generator=False)
 anatomy=load_support_geometry();means=[];chols=[]
 for side in ('left','right'):
  means.append(torch.tensor(anatomy[side]['mean'],device=device).float())
  chols.append(torch.linalg.cholesky(torch.tensor(anatomy[side]['covariance'],device=device).float()))
 means=torch.stack(means);chols=torch.stack(chols)
 n,T=128,96
 side=torch.arange(n,device=device)%2
 truth=means[side]+torch.einsum('bij,bj->bi',chols[side],torch.randn(n,6,device=device))
 # A sequence of controlled foot rolls touches the lowest support point at every frame.
 pitch=torch.linspace(-1.15,.4,T,device=device)[None].expand(n,-1)
 yaw=torch.rand(n,1,device=device)*6.28
 length=.18+.06*torch.rand(n,T,device=device)
 direction=torch.stack((pitch.cos()*yaw.cos(),pitch.sin(),pitch.cos()*yaw.sin()),-1)
 ankle=torch.zeros(n,T,3,device=device)
 ankle[...,0]=torch.arange(T,device=device)[None]*.005
 toe=ankle+length[...,None]*direction
 pts=support_point_positions(ankle,toe,truth)
 contact=pts[...,1].argmin(-1)
 offset=pts[...,1].min(-1).values
 ankle[...,1]-=offset;toe[...,1]-=offset
 lengths=torch.full((n,),T,device=device,dtype=torch.long)
 out=[]
 for noise_sd,ground_error in ((0.,0.),(.002,0.),(.002,.01)):
  noise=torch.randn(n,T,device=device)*noise_sd
  shift=torch.stack((torch.zeros_like(noise),noise+ground_error,torch.zeros_like(noise)),-1)
  aa=ankle+shift;tt=toe+shift
  d,u,L,_=foot_frame(aa,tt)
  design=torch.stack((L.squeeze(-1)*d[...,1],L.squeeze(-1)*u[...,1]),-1)
  estimates=[];ranks=[]
  for i in range(n):
   est=[]
   for point in range(3):
    ix=contact[i]==point
    mat=design[i,ix];target=-aa[i,ix,1]
    rank=int(torch.linalg.matrix_rank(mat)) if len(mat) else 0
    ranks.append(rank)
    est.append(torch.linalg.lstsq(mat,target).solution if rank==2 else torch.full((2,),float('nan'),device=device))
   estimates.append(torch.cat(est))
  ls=torch.stack(estimates);valid=torch.isfinite(ls).all(1)
  qm,qc=post.geometry_encoder(aa,tt,lengths,side)
  whiten=torch.linalg.solve_triangular(qc,(truth-qm)[...,None],upper=False).squeeze(-1)
  qerr=(qm-truth).norm(dim=-1);base=(means[side]-truth).norm(dim=-1)
  for i in range(n):
   out.append(dict(noise_sd_m=noise_sd,ground_error_m=ground_error,fixture=i,side=int(side[i]),
    posterior_error=float(qerr[i]),anatomical_mean_error=float(base[i]),
    posterior_95_covered=bool(whiten[i].square().sum()<=12.5916),
    posterior_sd=float(qc[i].square().sum(-1).sqrt().mean()),
    ls_error=float((ls[i]-truth[i]).norm()) if valid[i] else None,
    all_points_identifiable=bool(valid[i])))
 summary={}
 for ns,ge in ((0.,0.),(.002,0.),(.002,.01)):
  rs=[r for r in out if r['noise_sd_m']==ns and r['ground_error_m']==ge]
  summary[f'noise{ns}_offset{ge}']={k:ci([r[k] for r in rs]) for k in
   ('posterior_error','anatomical_mean_error','posterior_95_covered','posterior_sd','ls_error','all_points_identifiable')}
  summary[f'noise{ns}_offset{ge}']['by_side']={str(s):{k:ci([r[k] for r in rs if r['side']==s])
   for k in ('posterior_error','posterior_95_covered','ls_error')} for s in (0,1)}
 dump(STORE/'geometry_identifiability_cases.json',out)
 dump(HERE/'results'/'geometry_identifiability.json',dict(summary=summary,
  design='Known per-frame lowest support point and zero ground, varied pitch and yaw. Linear height equations identify offsets when rank 2 per point.',
  limitation='Synthetic known-contact observations are not inputs to the learned encoder. These fixtures are outside the real-motion distribution and cannot establish anatomical accuracy.'))
 print('geometry identifiability complete',flush=True)
if __name__=='__main__':
 main()
 dump(STORE/'geometry_identifiability_complete.json',dict(stage='geometry_identifiability'))
