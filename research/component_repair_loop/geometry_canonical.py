"""Test horizontal rigid-motion canonicalization of the frozen geometry encoder."""
from common import *
from models.foot_contact.geometry import foot_frame
from models.foot_contact.semantics import support_indices

def canonical(a,t):
 # A single rigid transform per foot sequence, preserving floor height.
 v=t[:,0]-a[:,0];norm=torch.linalg.vector_norm(v[:,[0,2]],dim=-1).clamp_min(1e-8)
 c=v[:,0]/norm;s=v[:,2]/norm
 def transform(x):
  dx=x[...,0]-a[:,0,0,None];dz=x[...,2]-a[:,0,2,None]
  return torch.stack((dx*c[:,None]+dz*s[:,None],x[...,1],-dx*s[:,None]+dz*c[:,None]),-1)
 return transform(a),transform(t)

@torch.inference_mode()
def main():
 d=device();torch.manual_seed(2026123230);post=baseline.models(d,generator=False);enc=post.geometry_encoder
 syn=[];nuis=[];real=[]
 for batch in range(16):
  b=8;side=torch.arange(b,device=d)%2;am=enc.anatomical_mean[side];ac=enc.anatomical_chol[side]
  truth=am+(ac@torch.randn(b,6,1,device=d)).squeeze(-1)
  time=torch.linspace(0,1,196,device=d)[None].expand(b,-1)
  pitch=-.6+time+.07*torch.randn(b,1,device=d)
  yaw=2*torch.pi*torch.rand(b,1,device=d)+.3*time
  direction=torch.stack((pitch.cos()*yaw.cos(),pitch.sin(),pitch.cos()*yaw.sin()),-1)
  up=torch.zeros_like(direction);up[...,1]=1
  up=torch.nn.functional.normalize(up-(up*direction).sum(-1,keepdim=True)*direction,dim=-1)
  st=(1+2*(torch.arange(b,device=d)%3))[:,None].expand(-1,196);ids=support_indices(st)
  coef=truth.reshape(b,3,2)[torch.arange(b,device=d)[:,None],ids]
  anchor=torch.randn(b,1,3,device=d)*.1;anchor[...,1]=0
  a=anchor-.2*(coef[...,0:1]*direction+coef[...,1:2]*up)
  t=a+.2*direction;noise=torch.randn_like(a)*.002;a=a+noise;t=t+noise
  l=torch.full((b,),196,device=d)
  raw,_=enc(a,t,l,side);can,_=enc(*canonical(a,t),l,side)
  dr,uu,ll,_=foot_frame(a,t);basis=torch.stack((ll*dr,ll*uu),-1)
  delta=(basis[:,1:]-basis[:,:-1])*20
  which=torch.nn.functional.one_hot(ids[:,1:],3).to(delta.dtype)
  A=(which[...,None,None]*delta[:,:,None]).permute(0,1,3,2,4).reshape(b,195,3,6)
  _,sv,v=torch.linalg.svd(A[:,:,[0,2]].reshape(b,-1,6),full_matrices=False)
  proj=(v.transpose(1,2)*(sv>1e-4)[:,None,:])@v
  def err(q):return (proj@(q-truth)[...,None]).squeeze(-1).norm(dim=-1)
  syn.extend(torch.stack((err(am),err(raw),err(can)),1).cpu().tolist())
  angle=.75;c=torch.cos(torch.tensor(angle,device=d));s=torch.sin(torch.tensor(angle,device=d))
  rot=torch.stack((torch.stack((c,c*0,s)),torch.tensor([0.,1.,0.],device=d),torch.stack((-s,c*0,c))))
  shift=torch.tensor([2.,0.,-3.],device=d)
  q,_=enc(*canonical(a@rot.T+shift,t@rot.T+shift),l,side)
  n=torch.linalg.solve_triangular(ac,(q-can)[...,None],upper=False).squeeze(-1).norm(dim=-1)
  nuis.extend(n.cpu().tolist())
 rows=read(HERE/'manifests/splits.json')['splits']['development'][:64]
 paths=torch.tensor(np.load(STORE/'contact_development.npz')['paths'],device=d).long()
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  fl=l.repeat_interleave(2);raw,_=enc(a,t,fl,side);can,_=enc(*canonical(a,t),fl,side)
  am=enc.anatomical_mean[side];st=paths[start:start+len(rr)].reshape(-1,196)
  valid=torch.arange(196,device=d)[None]<fl[:,None]
  def score(g):
   frame,edge=post.compatibility(a,t,g,fl)
   h=frame.gather(-1,st[...,None]).squeeze(-1)
   e=edge.gather(2,st[:,:-1,None,None].expand(-1,-1,1,7)).squeeze(2).gather(-1,st[:,1:,None]).squeeze(-1)
   return ((h*valid).sum(1)+(e*valid[:,1:]).sum(1))/(2*fl-1)
  vals=torch.stack((score(am),score(raw),score(can)),1).reshape(len(rr),2,3).mean(1)
  real.extend(vals.cpu().tolist())
 def col(v,i):return [r[i] for r in v]
 out=dict(synthetic_identifiable_error={k:ci(col(syn,i)) for i,k in enumerate(('anatomical_mean','raw','canonical'))},
  synthetic_canonical_minus_raw=ci([r[2]-r[1] for r in syn]),rigid_transform_change_sd=ci(nuis),
  real_logscore={k:ci(col(real,i)) for i,k in enumerate(('anatomical_mean','raw','canonical'))},
  real_canonical_minus_raw=ci([r[2]-r[1] for r in real]),
  scope='Synthetic foot bootstrap and real source bootstrap. Real paths are model-derived; physical scores evaluated in original coordinates.')
 out['gate_pass']=bool(out['rigid_transform_change_sd']['ci95'][1]<1e-4 and out['synthetic_canonical_minus_raw']['mean']<=0 and out['real_canonical_minus_raw']['ci95'][0]>=-.02)
 dump(HERE/'results/geometry_canonical.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
