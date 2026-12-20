"""Check recoverability of support offsets with correctly labeled synthetic contacts."""
from common import *
from geometry_contact_update import update,design
from models.foot_contact.geometry import support_point_positions,load_support_geometry
def main():
 torch.set_num_threads(2);torch.manual_seed(20261225);d=torch.device('cpu');n,T=256,196
 anatomy=load_support_geometry()
 mean=torch.tensor([anatomy[s]['mean'] for s in ('left','right')])[torch.arange(n)%2].float()
 chol=torch.linalg.cholesky(torch.tensor([anatomy[s]['covariance'] for s in ('left','right')]).float()+1e-6*torch.eye(6))[torch.arange(n)%2]
 truth=mean+(chol@torch.randn(n,6,1)).squeeze(-1)
 pitch=torch.linspace(-1.1,.5,T)[None].expand(n,-1);yaw=torch.rand(n,1)*6.28
 length=.18+.06*torch.rand(n,T)
 direction=torch.stack((pitch.cos()*yaw.cos(),pitch.sin(),pitch.cos()*yaw.sin()),-1)
 a=torch.zeros(n,T,3);a[...,0]=torch.arange(T)[None]*.005;t=a+length[...,None]*direction
 pts=support_point_positions(a,t,truth)
 # State semantics select only pad or tip. The heel is intentionally unobserved.
 selected=pts[:,:,1:,1].argmin(-1)+1
 state=torch.where(selected==2,5,1)
 h=pts[:,:,1:,1].min(-1).values;noise=torch.randn(n,T)*.002
 a[...,1]+=noise-h;t[...,1]+=noise-h
 l=torch.full((n,),T);out={}
 for offset in (0.,.01):
  est,A,y,test=update(a,t,state,l,mean,chol,.002,ground=offset)
  _,_,_,_=design(a,t,state) if False else (None,None,None,None)
  use=(torch.arange(T)[None]%10<5)&(torch.arange(T)[None]%5==0)
  # Projection onto the span of the actual observed linear equations.
  _,sv,vh=torch.linalg.svd(A*use[...,None],full_matrices=False)
  rank=(sv>1e-6).sum(-1);projection=(vh.transpose(1,2)*(sv>1e-6)[:,None,:])@vh
  def err(g):
   e=(projection@(g-truth)[...,None]).squeeze(-1).norm(dim=-1)
   height=((A@g[...,None]).squeeze(-1)-y).square()
   return e,((height*test).sum(-1)/test.sum(-1)).sqrt()
  m,hm=err(mean);e,he=err(est)
  out[str(offset)]=dict(rank=ci(rank.numpy()),mean_identifiable_error=ci(m.numpy()),repair_identifiable_error=ci(e.numpy()),
   paired_identifiable_change=ci((e-m).numpy()),heldout_height_change=ci((he-hm).numpy()))
 result=dict(results=out,scope='Known pad/tip contacts, Gaussian 2 mm height noise, zero or 10 mm ground error. Error projected onto identifiable row space. No real anatomical claim.')
 dump(HERE/'results/geometry_identifiable_contract.json',result);print(json.dumps(result))
if __name__=='__main__':main()
