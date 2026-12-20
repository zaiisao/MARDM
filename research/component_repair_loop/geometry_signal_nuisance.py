"""Compare identifiable anatomical signal with nuisance responses on paired fixtures."""
from common import *
from models.foot_contact.geometry import foot_frame
from models.foot_contact.semantics import support_indices

@torch.inference_mode()
def main():
 d=device();torch.manual_seed(2026122058)
 post=baseline.models(d,generator=False);enc=post.geometry_encoder
 records=[]
 for batch in range(16):
  b=16;T=196;side=torch.arange(b,device=d)%2
  mu=enc.anatomical_mean[side];ch=enc.anatomical_chol[side]
  true=mu+(ch@torch.randn(b,6,1,device=d)).squeeze(-1)
  time=torch.linspace(0,1,T,device=d)[None]
  pitch=-.7+1.1*time+.15*torch.randn(b,1,device=d)
  yaw=2*torch.pi*torch.rand(b,1,device=d)+.5*time
  direction=torch.stack((pitch.cos()*yaw.cos(),pitch.sin(),pitch.cos()*yaw.sin()),-1)
  up=torch.zeros_like(direction);up[...,1]=1
  up=torch.nn.functional.normalize(up-(up*direction).sum(-1,keepdim=True)*direction,dim=-1)
  state=(1+2*(torch.arange(b,device=d)%3))[:,None].expand(-1,T)
  ids=support_indices(state)
  anchor=torch.randn(b,1,3,device=d)*.1;anchor[...,1]=0
  noise=torch.randn(b,T,3,device=d)*.002
  ll=torch.full((b,),T,device=d)
  def fixture(g):
   c=g.reshape(b,3,2)[torch.arange(b,device=d)[:,None],ids]
   a=anchor-.2*(c[...,0:1]*direction+c[...,1:2]*up)+noise
   return a,a+.2*direction
  a,t=fixture(true);base,_=enc(a,t,ll,side)
  # One standard-normal anatomical principal-coordinate perturbation.
  signal=[]
  for k in range(6):
   dg=ch[:,:,k]
   ap,tp=fixture(true+dg);am,tm=fixture(true-dg)
   qp,_=enc(ap,tp,ll,side);qm,_=enc(am,tm,ll,side)
   observed=(qp-qm)/2
   # Horizontal velocity design determines which directions are identifiable.
   dd,uu,L,_=foot_frame(a,t)
   basis=torch.stack((L*dd,L*uu),-1)
   delta=(basis[:,1:]-basis[:,:-1])*20
   which=torch.nn.functional.one_hot(ids[:,1:],3).to(delta.dtype)
   A=(which[...,None,None]*delta[:,:,None]).permute(0,1,3,2,4).reshape(b,T-1,3,6)
   H=A[:,:,[0,2]].reshape(b,-1,6)
   _,sv,v=torch.linalg.svd(H,full_matrices=False)
   proj=(v.transpose(1,2)*(sv>1e-4)[:,None,:])@v
   target=(proj@dg[...,None]).squeeze(-1)
   response=(proj@observed[...,None]).squeeze(-1)
   signal.append((target,response))
  target=torch.stack([v[0] for v in signal],1);response=torch.stack([v[1] for v in signal],1)
  shift=torch.tensor([2.,0.,-3.],device=d);upshift=torch.tensor([0.,.02,0.],device=d)
  nuisance={}
  for name,delta in [('translation',shift),('ground_2cm',upshift)]:
   q,_=enc(a+delta,t+delta,ll,side)
   nuisance[name]=(q-base).norm(dim=-1)
  def white(v):
   return torch.linalg.solve_triangular(ch,v.transpose(1,2),upper=False).transpose(1,2)
  tw=white(target);rw=white(response)
  dot=(tw*rw).sum((1,2));norm=tw.square().sum((1,2)).clamp_min(1e-8)
  vals=dict(signal_target=norm.sqrt(),signal_response=rw.square().sum((1,2)).sqrt(),
   alignment=dot/norm,relative_error=(rw-tw).square().sum((1,2)).sqrt()/norm.sqrt(),
   nuisance_translation=torch.linalg.solve_triangular(ch,(enc(a+shift,t+shift,ll,side)[0]-base)[...,None],upper=False).squeeze(-1).norm(dim=-1),
   nuisance_ground=torch.linalg.solve_triangular(ch,(enc(a+upshift,t+upshift,ll,side)[0]-base)[...,None],upper=False).squeeze(-1).norm(dim=-1))
  records.extend([{k:float(v[i]) for k,v in vals.items()} for i in range(b)])
 out={k:ci([r[k] for r in records]) for k in records[0]}
 out['scope']='256 independent synthetic feet, known SMPL geometry, fixed foot pose sweep and position noise. Six paired anatomical-Cholesky directions, projected onto the horizontal velocity design row space. Nuisance shifts preserve anatomy. Bootstrap over synthetic feet.'
 dump(HERE/'results/geometry_signal_nuisance.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
