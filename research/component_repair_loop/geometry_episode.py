"""Estimate observable foot offsets from within-episode stationary positions."""
from common import *
from models.foot_contact.geometry import foot_frame,support_point_positions
from models.foot_contact.semantics import support_indices
import torch.nn.functional as F

def design(a,t,st,lens):
 d,u,L,_=foot_frame(a,t)
 basis=torch.stack((L*d,L*u),-1)
 ids=support_indices(st)
 A=(F.one_hot(ids,3)[...,None,None]*basis[:,:,None]).permute(0,1,3,2,4).reshape(len(a),196 if a.shape[1]==196 else a.shape[1],3,6)
 A=A[:,:,[0,2]];b=a[:,:,[0,2]]
 stick=((st==1)|(st==3)|(st==5))&(torch.arange(a.shape[1])[None]<lens[:,None])
 same=torch.zeros_like(stick);same[:,1:]=stick[:,1:]&stick[:,:-1]&(st[:,1:]==st[:,:-1])
 start=stick&~same
 group=start.long().cumsum(1).clamp_min(1)-1
 n=a.shape[1];index=group[...,None]
 count=torch.zeros(len(a),n).scatter_add_(1,group,stick.float())
 good=stick&(count.gather(1,group)>=6)
 # Consecutive frames in each episode alternate between fit and test.
 fit=good&(torch.arange(n)[None]%2==0);test=good&~fit
 def center(v):
  shape=v.shape;v=v.reshape(len(a),n,-1)
  idx=group[...,None].expand_as(v)
  sums=torch.zeros_like(v).scatter_add_(1,idx,v*fit[...,None])
  den=torch.zeros(len(a),n).scatter_add_(1,group,fit.float()).clamp_min(1)
  avg=(sums/den[...,None]).gather(1,idx)
  return (v-avg).reshape(shape)
 return center(A),center(b),fit,test

def solve(A,b,fit,mu,ch,sd):
 H=(A@ch[:,None])*fit[...,None,None]/sd
 e=((A@mu[:,None,:,None]).squeeze(-1)+b)*fit[...,None]/sd
 H=H.reshape(len(A),-1,6);e=e.reshape(len(A),-1,1)
 return mu+(ch@torch.linalg.solve(torch.eye(6)[None]+H.transpose(1,2)@H,-H.transpose(1,2)@e)).squeeze(-1)

def err(A,b,test,g):
 v=(A@g[:,None,:,None]).squeeze(-1)+b
 return ((v.square().sum(-1)*test).sum(1)/test.sum(1).clamp_min(1)).sqrt()

def main():
 torch.set_num_threads(2);torch.manual_seed(20261226)
 post=baseline.models(torch.device('cpu'),generator=False);enc=post.geometry_encoder
 n,T=256,96;side=torch.arange(n)%2;mu=enc.anatomical_mean[side];ch=enc.anatomical_chol[side]
 truth=mu+(ch@torch.randn(n,6,1)).squeeze(-1)
 pitch=torch.linspace(-.9,.6,T)[None]+.15*torch.randn(n,1);yaw=torch.rand(n,1)*6.28
 d=torch.stack((pitch.cos()*yaw.cos(),pitch.sin(),pitch.cos()*yaw.sin()),-1)
 u=torch.zeros_like(d);u[...,1]=1;u=F.normalize(u-d*d[...,1:2],dim=-1)
 L=.2;st=torch.where((side==0)[:,None],torch.ones(n,T,dtype=torch.long),torch.full((n,T),5))
 ix=support_indices(st[:,0]);coef=truth.reshape(n,3,2)[torch.arange(n),ix]
 anchor=torch.randn(n,1,3)*.1
 a=anchor-L*(coef[:,None,0:1]*d+coef[:,None,1:2]*u);t=a+L*d
 noise=torch.randn(n,T,3)*.002;a=a+noise;t=t+noise
 A,b,fit,test=design(a,t,st,torch.full((n,),T))
 est=solve(A,b,fit,mu,ch,.002)
 _,sv,v=torch.linalg.svd((A*fit[...,None,None]).reshape(n,-1,6),full_matrices=False)
 proj=(v.transpose(1,2)*(sv>1e-4)[:,None,:])@v
 def ident(g):return (proj@(g-truth)[...,None]).squeeze(-1).norm(dim=-1)
 synthetic=dict(rank=ci((sv>1e-4).sum(-1)),prior_error=ci(ident(mu)),repair_error=ci(ident(est)),
  heldout_before=ci(err(A,b,test,mu)),heldout_after=ci(err(A,b,test,est)))
 rows=read(HERE/'manifests/splits.json')['splits']['development']
 q=dict(np.load(STORE/'geometry_development.npz'));paths=dict(np.load(STORE/'contact_development.npz'))['paths']
 sd=float(post.scales()['contact_height_sd'].detach());records=[]
 with torch.no_grad():
  for i in range(0,len(rows),8):
   rr=rows[i:i+8];x,l,m,s=baseline.tensors(rr,torch.device('cpu'));_,a,t,side=baseline.feet(x,l,m,s)
   sl=slice(2*i,2*(i+len(rr)));g=torch.tensor(q['qm'][sl]);st=torch.tensor(paths[i:i+len(rr)]).reshape(-1,196);ll=l.repeat_interleave(2)
   A,b,f,test=design(a,t,st,ll);new=solve(A,b,f,g,enc.anatomical_chol[side],sd)
   delta=err(A,b,test,new)-err(A,b,test,g)
   def height(gg):
    pts=support_point_positions(a,t,gg);h=pts.gather(2,support_indices(st)[...,None,None].expand(-1,-1,1,3)).squeeze(2)[...,1]
    mask=(st!=0)&(torch.arange(196)[None]<ll[:,None])
    return ((h.square()*mask).sum(1)/mask.sum(1).clamp_min(1)).sqrt()
   dh=height(new)-height(g);ok=(f.sum(1)>=2)&(test.sum(1)>=2)
   for j,r in enumerate(rr):
    take=ok[2*j:2*j+2]
    if take.any():records.append(dict(id=r['source_id'],drift=float(delta[2*j:2*j+2][take].mean()),height=float(dh[2*j:2*j+2][take].mean())))
 out=dict(synthetic=synthetic,real=dict(heldout_drift_change=ci([r['drift'] for r in records]),height_change=ci([r['height'] for r in records])),
  scope='Fixed P3 inferred states, alternating frames of >=6-frame sticking episodes. Encoder already sees all frames. Synthetic known geometry and 2 mm position noise. Real anatomy and state truth unknown.')
 dump(STORE/'geometry_episode_cases.json',records);dump(HERE/'results/geometry_episode.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
