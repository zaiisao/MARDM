"""Regularized geometry estimation from identifiable fixed-contact height equations."""
from common import *
from generator import setup
from cv_stats import sample_chain
from models.foot_contact.geometry import foot_frame,support_point_positions
import argparse
def design(a,t,state):
 d,u,L,_=foot_frame(a,t)
 v=torch.cat((L*d[...,1:2],L*u[...,1:2]),-1)
 point=torch.where(state>=5,2,1)
 mat=torch.nn.functional.one_hot(point,3).to(a.dtype)[...,None]*v[...,None,:]
 return mat.reshape(*state.shape,6),-a[...,1],state!=0
def update(a,t,state,length,mean,chol,sd,ground=0.):
 A,y,contact=design(a,t,state)
 y=y+ground
 frame=torch.arange(a.shape[1],device=a.device)[None]
 use=contact&(frame<length[:,None])&((frame%10)<5)&(frame%5==0)
 test=contact&(frame<length[:,None])&((frame%10)>=5)
 Afit=A*use[...,None];yy=y*use
 # Gaussian anatomical prior in whitened coordinates. Independent subsampling limits temporal overcount.
 H=Afit@chol/sd
 rhs=(yy-(Afit@mean[...,None]).squeeze(-1))/sd
 precision=torch.eye(6,device=a.device,dtype=a.dtype)+H.transpose(1,2)@H
 delta=torch.linalg.solve(precision,H.transpose(1,2)@rhs[...,None]).squeeze(-1)
 est=mean+(chol@delta[...,None]).squeeze(-1)
 return est,A,y,test
def evaluate_arrays(a,t,st,l,mean,chol,q,sd,truth=None):
 est,A,y,test=update(a,t,st,l,mean,chol,sd)
 def error(g):
  e=((A@g[...,None]).squeeze(-1)-y).square()
  return ((e*test).sum(-1)/test.sum(-1).clamp_min(1)).sqrt()
 valid=test.sum(-1)>=2
 out=dict(est=est,valid=valid,baseline=error(q),anatomical=error(mean),repair=error(est))
 if truth is not None:
  out.update(q_error=(q-truth).norm(dim=-1),mean_error=(mean-truth).norm(dim=-1),repair_error=(est-truth).norm(dim=-1))
 return out
def summarize(v):
 valid=v['valid'];return {k:ci(t[valid].cpu().numpy()) for k,t in v.items() if k not in ('est','valid')} | {'paired_height_rmse_change':ci((v['repair']-v['baseline'])[valid].cpu().numpy())}
@torch.inference_mode()
def main():
 d,model,post,_=setup();enc=post.geometry_encoder;torch.manual_seed(20261224)
 n,T=128,96;side=torch.arange(n,device=d)%2
 mean=enc.anatomical_mean[side];chol=enc.anatomical_chol[side]
 truth=mean+(chol@torch.randn(n,6,1,device=d)).squeeze(-1)
 pitch=torch.linspace(-1.15,.4,T,device=d)[None].expand(n,-1);yaw=torch.rand(n,1,device=d)*6.28
 L=.18+.06*torch.rand(n,T,device=d)
 direction=torch.stack((pitch.cos()*yaw.cos(),pitch.sin(),pitch.cos()*yaw.sin()),-1)
 a=torch.zeros(n,T,3,device=d);a[...,0]=torch.arange(T,device=d)*.005
 t=a+L[...,None]*direction;pts=support_point_positions(a,t,truth)
 contact=pts[...,1].argmin(-1);st=torch.where(contact==2,5,1)
 shift=pts[...,1].min(-1).values;a[...,1]-=shift;t[...,1]-=shift
 noise=torch.randn(n,T,device=d)*.002;a[...,1]+=noise;t[...,1]+=noise
 lens=torch.full((n,),T,device=d,dtype=torch.long);q,_=enc(a,t,lens,side)
 sd=post.scales()['contact_height_sd'].detach()
 synth=evaluate_arrays(a,t,st,lens,mean,chol,q,sd,truth)
 out=dict(synthetic=summarize(synth),scope='Ground and contact labels assumed known; synthetic roll labels select lowest point. Real paths are inferred, not anatomical truth. Fixed P3 contact SD used as regularization scale; no calibrated posterior covariance claim.')
 rows=read(HERE/'manifests/splits.json')['splits']['development'];rng=torch.Generator().manual_seed(20261224)
 records=[]
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,s=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,s);fl=l.repeat_interleave(2)
  q,_=enc(a,t,fl,side);f,v=post.compatibility(a,t,q,fl)
  txt=model.encode_text([r['caption'] for r in rr]).repeat_interleave(2,0);ini,edge=post.contact_prior(txt,q,side,a.shape[1])
  paths=sample_chain(ini.cpu(),f.cpu(),(edge+v).cpu(),fl.cpu(),1,rng)[0].to(d)
  met=evaluate_arrays(a,t,paths,fl,enc.anatomical_mean[side],enc.anatomical_chol[side],q,sd)
  for i,r in enumerate(rr):
   valid=met['valid'][2*i:2*i+2]
   if valid.any():
    records.append(dict(id=r['source_id'],**{k:float(vv[2*i:2*i+2][valid].mean()) for k,vv in met.items() if k not in ('est','valid')}))
 out['real_development']={k:ci([r[k] for r in records]) for k in ('baseline','anatomical','repair')}
 out['real_development']['paired_height_rmse_change']=ci([r['repair']-r['baseline'] for r in records])
 dump(STORE/'geometry_contact_update_cases.json',records);dump(HERE/'results/geometry_contact_update.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 torch.set_num_threads(2);main()
