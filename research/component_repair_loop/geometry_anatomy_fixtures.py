"""Test posterior anatomy estimation where synthetic geometry is known."""
from common import *
from models.foot_contact.geometry import foot_frame
from models.foot_contact.semantics import support_indices
from geometry_episode import design
from diagnostics.components import text_encoder,encode

@torch.inference_mode()
def main():
 d=device();torch.manual_seed(2026122056)
 post=baseline.models(d,generator=False);enc=post.geometry_encoder
 rows=read(HERE/'manifests/splits.json')['splits']['development'][:64]
 clip=text_encoder(d);records=[]
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];b=2*len(rr);side=torch.arange(2,device=d).repeat(len(rr))
  am=enc.anatomical_mean[side];ac=enc.anatomical_chol[side]
  truth=am+(ac@torch.randn(b,6,1,device=d)).squeeze(-1)
  # Sweep foot orientation while the prescribed support remains planted.
  time=torch.linspace(0,1,196,device=d)[None].expand(b,-1)
  pitch=-.6+1.0*time+.07*torch.randn(b,1,device=d)
  yaw=2*torch.pi*torch.rand(b,1,device=d)+.3*time
  direction=torch.stack((pitch.cos()*yaw.cos(),pitch.sin(),pitch.cos()*yaw.sin()),-1)
  up=torch.zeros_like(direction);up[...,1]=1
  up=torch.nn.functional.normalize(up-(up*direction).sum(-1,keepdim=True)*direction,dim=-1)
  length=.2
  st=(1+2*(torch.arange(b,device=d)%3))[:,None].expand(-1,196)
  ids=support_indices(st);coef=truth.reshape(b,3,2)[torch.arange(b,device=d)[:,None],ids]
  anchor=torch.randn(b,1,3,device=d)*.1;anchor[...,1]=0
  ankle=anchor-length*(coef[...,0:1]*direction+coef[...,1:2]*up)
  toe=ankle+length*direction
  noise=torch.randn(b,196,3,device=d)*.002
  ankle=ankle+noise;toe=toe+noise
  ll=torch.full((b,),196,device=d,dtype=torch.long)
  qm,qc=enc(ankle,toe,ll,side)
  text=encode(clip,[r['caption'] for r in rr],d).repeat_interleave(2,0)
  pm,pc=post.geometry_population(text,side)
  direction,up,length,_=foot_frame(ankle,toe)
  basis=torch.stack((length*direction,length*up),-1)
  delta=(basis[:,1:]-basis[:,:-1])*20
  which=torch.nn.functional.one_hot(ids[:,1:],3).to(delta.dtype)
  A=(which[...,None,None]*delta[:,:,None]).permute(0,1,3,2,4).reshape(b,195,3,6)
  H=A[:,:,[0,2]].reshape(b,-1,6)
  _,sv,v=torch.linalg.svd(H,full_matrices=False)
  proj=(v.transpose(1,2)*(sv>1e-4)[:,None,:])@v
  def dist(mu):
   delta=mu-truth
   return (delta.norm(dim=-1), (proj@delta[...,None]).squeeze(-1).norm(dim=-1))
  ds={k:dist(mu) for k,mu in [('anatomy_mean',am),('text_prior_mean',pm),('posterior_mean',qm)]}
  for j,r in enumerate(rr):
   sl=slice(2*j,2*j+2)
   records.append(dict(id=r['source_id'],**{k:dict(full=float(v[0][sl].mean()),identifiable=float(v[1][sl].mean())) for k,v in ds.items()},
    rank=float((sv[sl]>1e-4).sum(-1).float().mean())))
 out=dict(n=len(records),metrics={k:{t:ci([r[k][t] for r in records]) for t in ('full','identifiable')} for k in ds},
  paired={k:{t:ci([r[k][t]-r['anatomy_mean'][t] for r in records]) for t in ('full','identifiable')} for k in ('text_prior_mean','posterior_mean')},
  rank=ci([r['rank'] for r in records]),scope='Known SMPL Gaussian geometry, synthetic planted supports, variable foot orientation and 2 mm common position noise. Each fixture observes one support point. Identifiable error projects onto the velocity design row space. Synthetic distribution differs from recorded motion; this does not measure anatomical error on people.')
 dump(STORE/'geometry_anatomy_fixture_cases.json',records);dump(HERE/'results/geometry_anatomy_fixtures.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
