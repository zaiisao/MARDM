"""Ground-independent geometry screen using fixed sticking transitions."""
from common import *
from models.foot_contact.geometry import foot_frame,support_point_positions
from models.foot_contact.semantics import classify_contact_transitions,support_indices
import torch.nn.functional as F

def design(a,t,st,lens):
 d,u,L,_=foot_frame(a,t)
 # Each point is ankle + L * (along*d + up*u). The same destination
 # point is used at both ends, exactly as in the physical likelihood.
 basis=torch.stack((L*d,L*u),-1)   # [B,T,3,2]
 ids=support_indices(st[:,1:])
 which=F.one_hot(ids,3).to(a.dtype)
 delta=(basis[:,1:]-basis[:,:-1])*20
 A=(which[...,None,None]*delta[:,:,None]).transpose(-1,-2).transpose(-1,-2)
 A=A.permute(0,1,3,2,4).reshape(len(a),a.shape[1]-1,3,6)
 b=torch.diff(a,dim=1)*20
 A=A[:,:,[0,2]];b=b[:,:,[0,2]]
 valid=(torch.arange(a.shape[1]-1)[None]+1<lens[:,None])&(classify_contact_transitions(st[:,:-1],st[:,1:])==0)
 return A,b,valid

def fit(A,b,valid,mu,chol,sd):
 H=(A@chol[:,None])*valid[...,None,None]/sd
 e=((A@mu[:,None,:,None]).squeeze(-1)+b)*valid[...,None]/sd
 H=H.reshape(len(A),-1,6);e=e.reshape(len(A),-1,1)
 I=torch.eye(6)[None]
 z=torch.linalg.solve(I+H.transpose(1,2)@H,-H.transpose(1,2)@e)
 return mu+(chol@z).squeeze(-1)
def error(A,b,mask,g):
 v=(A@g[:,None,:,None]).squeeze(-1)+b
 return ((v.square().sum(-1)*mask).sum(1)/mask.sum(1).clamp_min(1)).sqrt()

def main():
 torch.set_num_threads(2);torch.manual_seed(20261225)
 post=baseline.models(torch.device('cpu'),generator=False)
 enc=post.geometry_encoder;sd=float(post.scales()['stick_speed_sd'].detach())
 n,T=256,96;side=torch.arange(n)%2
 mu=enc.anatomical_mean[side];ch=enc.anatomical_chol[side]
 truth=mu+(ch@torch.randn(n,6,1)).squeeze(-1)
 pitch=torch.linspace(-.9,.6,T)[None]+.15*torch.randn(n,1)
 yaw=torch.rand(n,1)*6.28
 d=torch.stack((pitch.cos()*yaw.cos(),pitch.sin(),pitch.cos()*yaw.sin()),-1)
 u=torch.zeros_like(d);u[...,1]=1;u=u-d*d[...,1:2];u=F.normalize(u,dim=-1)
 L=torch.full((n,T,1),.2)
 st=torch.where((side==0)[:,None],torch.ones(n,T,dtype=torch.long),torch.full((n,T),5,dtype=torch.long))
 idx=support_indices(st[:,0]);coef=truth.reshape(n,3,2)[torch.arange(n),idx]
 anchor=torch.randn(n,1,3)*.1
 a=anchor-L*(coef[:,None,0:1]*d+coef[:,None,1:2]*u)
 t=a+L*d
 noise=torch.randn(n,T,3)*.002;a=a+noise;t=t+noise
 lens=torch.full((n,),T)
 A,b,valid=design(a,t,st,lens)
 tm=torch.arange(T-1)[None]
 use=valid&(tm%10<5)&(tm%2==0);test=valid&(tm%10>=6)&(tm%2==0)
 est=fit(A,b,use,mu,ch,sd)
 # Compare only directions observed by each fixture.
 _,s,v=torch.linalg.svd((A*use[...,None,None]).reshape(n,-1,6),full_matrices=False)
 proj=(v.transpose(1,2)*(s>1e-4)[:,None,:])@v
 def ident(g):return (proj@(g-truth)[...,None]).squeeze(-1).norm(dim=-1)
 synth=dict(rank=ci((s>1e-4).sum(-1)),prior_error=ci(ident(mu)),repair_error=ci(ident(est)),
  heldout_velocity_before=ci(error(A,b,test,mu)),heldout_velocity_after=ci(error(A,b,test,est)))
 # World translations and ground offsets must not change velocity equations.
 A2,b2,_=design(a+torch.tensor([2.,.01,-3.]),t+torch.tensor([2.,.01,-3.]),st,lens)
 invariant=float(max((A-A2).abs().max(),(b-b2).abs().max()))
 rows=read(HERE/'manifests/splits.json')['splits']['development']
 q=dict(np.load(STORE/'geometry_development.npz'));paths=dict(np.load(STORE/'contact_development.npz'))['paths']
 vals=[]
 with torch.no_grad():
  for i in range(0,len(rows),8):
   rr=rows[i:i+8];x,l,m,ss=baseline.tensors(rr,torch.device('cpu'));_,aa,tt,side=baseline.feet(x,l,m,ss)
   ix=slice(2*i,2*(i+len(rr)));state=torch.tensor(paths[i:i+len(rr)]).reshape(-1,196)
   ll=l.repeat_interleave(2);mu=torch.tensor(q['qm'][ix]);chol=enc.anatomical_chol[side]
   AA,bb,v=design(aa,tt,state,ll);time=torch.arange(195)[None]
   use=v&(time%10<5)&(time%2==0);test=v&(time%10>=6)&(time%2==0)
   new=fit(AA,bb,use,mu,chol,sd)
   olderr=error(AA,bb,test,mu);newerr=error(AA,bb,test,new)
   def height(g):
    pts=support_point_positions(aa,tt,g);ids=support_indices(state)
    h=pts.gather(2,ids[...,None,None].expand(-1,-1,1,3)).squeeze(2)[...,1]
    mask=(state!=0)&(torch.arange(196)[None]<ll[:,None])
    return ((h.square()*mask).sum(1)/mask.sum(1).clamp_min(1)).sqrt()
   h0=height(mu);h1=height(new)
   for j,r in enumerate(rr):
    good=(test[2*j:2*j+2].sum(1)>=2)&(use[2*j:2*j+2].sum(1)>=2)
    if good.any():
     sl=slice(2*j,2*j+2)
     vals.append(dict(id=r['source_id'],velocity_change=float((newerr[sl]-olderr[sl])[good].mean()),
      height_change=float((h1[sl]-h0[sl])[good].mean())))
 out=dict(synthetic=synth,translation_max_error=invariant,real=dict(
  velocity_change=ci([r['velocity_change'] for r in vals]),height_change=ci([r['height_change'] for r in vals])),
  scope='Fixed inferred sticking paths, alternating fit and test blocks. Ground-independent velocity equations; encoder mean already sees all frames. Real accuracy is unknown.')
 dump(STORE/'geometry_stationary_cases.json',vals);dump(HERE/'results/geometry_stationary.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
