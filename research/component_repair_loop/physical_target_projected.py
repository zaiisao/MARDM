"""Fit a frozen xstart residual from bounded physical targets on native predictions.

The per-example optimizer is used only to construct training targets. Generation
uses the fitted linear residual and the unmodified native DDPM/MAR schedule.
"""
from common import *
from models.AE import AE_models
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import classify_contact_transitions,support_indices
from utils.motion_process import recover_from_ric
from temporal_plan import ordered
from event_plan import features as event_features
import argparse

def decoder():
 ae=AE_models['AE_Model'](input_width=67)
 ae.load_state_dict(torch.load(baseline.AE,map_location='cpu',weights_only=False)['ae'])
 return ae.eval().requires_grad_(False)
def batch(z,p,ix):
 lens=torch.tensor(z['lengths'][ix]).repeat_interleave(2);nt=49
 mask=torch.tensor(z['mask'][ix]).repeat_interleave(2,0)
 context=torch.tensor(z['context'][ix]).repeat_interleave(2,0)
 st=torch.tensor(z['states'][ix]).reshape(-1,2,196)
 geom=torch.tensor(z['geometry'][ix]).repeat_interleave(2,0)
 return lens,mask,context,st,geom
def measure(ae,latent,lens,st,geom,m,sd):
 yy=ae.decode(latent.permute(0,2,1))
 if yy.shape[-1]!=67:yy=yy.permute(0,2,1)
 yy=yy*sd+m
 joints=recover_from_ric(yy,22)
 a,t,_=feet_from_world_joints(joints)
 pts=support_point_positions(a.reshape(-1,196,3),t.reshape(-1,196,3),geom.reshape(-1,6)).reshape(-1,2,196,3,3)
 dest=support_indices(st[:,:,1:])[...,None,None].expand(-1,-1,-1,1,3)
 vel=(pts[:,:,1:].gather(3,dest)-pts[:,:,:-1].gather(3,dest)).squeeze(3)*20
 valid=(torch.arange(195)[None,None,:]+1<lens[:,None,None])
 stick=(classify_contact_transitions(st[:,:,:-1],st[:,:,1:])==0)&valid
 air=(st[:,:,:-1]==0)&(st[:,:,1:]==0)&valid
 def mean(v,mask):return (v*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
 speed2=vel[...,[0,2]].square().sum(-1)
 root=joints[:,:,0];root_speed=torch.diff(root[:,:,[0,2]],dim=1).norm(dim=-1)
 fr=torch.arange(195)[None]<lens[:,None]-1
 travel=(root_speed*fr).sum(-1)
 swing=mean(speed2.sqrt(),air)
 return mean(speed2,stick),joints,travel,swing,stick.any((1,2)),yy
def projected_direction(ae,cur,grad,mask,lens,m,sd,non):
 # Damped Gauss-Newton projection against root and unrelated joint motion.
 valid=torch.arange(196)[None]<lens[:,None]
 def pose(x):
  y=ae.decode(x.permute(0,2,1))
  if y.shape[-1]!=67:y=y.permute(0,2,1)
  j=recover_from_ric(y*sd+m,22)[:,:,[0]+non]
  return (j*valid[...,None,None]).flatten(1)/(lens.float()*3*(len(non)+1)).sqrt()[:,None]
 x=cur.detach().requires_grad_(True);out=pose(x)
 def operator(v):
  _,jv=torch.autograd.functional.jvp(pose,x,v,create_graph=False)
  jt=torch.autograd.grad(out,x,jv,retain_graph=True)[0]*mask[...,None]
  return v+100.*jt
 b=grad.detach()*mask[...,None];v=torch.zeros_like(b);r=b.clone();p=r.clone()
 def dot(a,b):return (a*b).sum((1,2),keepdim=True)
 rr=dot(r,r)
 for _ in range(12):
  ap=operator(p);alpha=rr/dot(p,ap).clamp_min(1e-20)
  v=v+alpha*p;r=r-alpha*ap;new=dot(r,r)
  p=r+(new/rr.clamp_min(1e-20))*p;rr=new
 return -v

def targets(z,pr,limit,start_at=0):
 ae=decoder();m=torch.tensor(np.load(DATA/'Mean.npy')).float();sd=torch.tensor(np.load(DATA/'Std.npy')).float()
 groups=dict(np.load(STORE/'hidden_plan_train.npz'))['groups'];pred=torch.tensor(pr['pred']);out=[];indices=[];records=[]
 non=[1,2,3,6,9,12,13,14,15,16,17,18,19,20,21]
 from utils.motion_process import t2m_kinematic_chain
 bones=sorted({tuple(sorted((a,b))) for chain in t2m_kinematic_chain for a,b in zip(chain[:-1],chain[1:])})
 bi=torch.tensor(bones)
 for start in range(start_at,min(limit,len(z['indices'])),2):
  ix=np.arange(start,min(start+2,limit,len(z['indices'])))
  lens,mask,ctx,st,g=batch(z,pr,ix);base=ctx.clone()
  # Stored native predictions are [masked token, variant, 512].
  for j,i in enumerate(ix):
   pp=pred[groups==i]
   for v in range(2):base[2*j+v,mask[2*j+v]]=pp[:,v]
  with torch.no_grad():
   speed,j,travel,swing,has,_=measure(ae,base,lens,st,g,m,sd)
   j0=j.clone();s0=speed.clone();tr0=travel.clone();sw0=swing.clone()
   bone0=(j0[:,:,bi[:,0]]-j0[:,:,bi[:,1]]).norm(dim=-1)
  cur=base.clone()
  for step in range(4):
   cur=cur.detach().requires_grad_(True)
   speed,*_=measure(ae,cur,lens,st,g,m,sd)
   grad=torch.autograd.grad(speed.sum(),cur)[0]*mask[...,None]
   direction=projected_direction(ae,cur.detach(),grad,mask,lens,m,sd,non)
   direction=direction/direction.square().mean((1,2),keepdim=True).sqrt().clamp_min(1e-12)
   direction=direction.detach();cur=cur.detach()
   with torch.no_grad():
    best=cur.clone();best_sp=speed.detach().clone();accepted=torch.zeros(len(cur),dtype=torch.bool)
    for alpha in (.05,.025,.0125,.00625,.003125,.0015625,.00078125,.000390625):
     cand=cur+alpha*direction
     sp,jj,tr,sw,_,_=measure(ae,cand,lens,st,g,m,sd)
     valid=torch.arange(196)[None]<lens[:,None]
     def rms(v):return ((v.square().mean(tuple(range(2,v.ndim)))*valid).sum(-1)/lens).sqrt()
     root=rms(jj[:,:,0:1]-j0[:,:,0:1]);other=rms(jj[:,:,non]-j0[:,:,non])
     bl=(jj[:,:,bi[:,0]]-jj[:,:,bi[:,1]]).norm(dim=-1)
     bone=((bl-bone0).abs()*valid[...,None]).amax((1,2))
     ok=(~accepted)&has&(sp<best_sp)&(root<=.005)&(other<=.005)&(bone<=.01)&(tr>=.9*tr0)&(sw>=.9*sw0)
     best[ok]=cand[ok];best_sp[ok]=sp[ok];accepted|=ok
    cur=best
  with torch.no_grad():
   sp,jj,tr,sw,_,_=measure(ae,cur,lens,st,g,m,sd)
   for k in range(len(cur)):
    records.append(dict(source=int(ix[k//2]),variant=k%2,has_stick=bool(has[k]),
     speed_before=float(s0[k].sqrt()),speed_after=float(sp[k].sqrt()),
     root_travel_ratio=float(tr[k]/tr0[k].clamp_min(1e-9)),swing_ratio=float(sw[k]/sw0[k].clamp_min(1e-9))))
   out.append((cur-base)[mask]);indices.extend(ix.tolist())
 return torch.cat(out),records
def main():
 torch.set_num_threads(2)
 z=dict(np.load(STORE/'paired_local_train.npz'));pr=dict(np.load(STORE/'contextual_native_train.npz'))
 delta,rows=targets(z,pr,16)
 dump(STORE/'physical_target_projected_cases.json',rows)
 torch.save(delta,STORE/'physical_target_projected.pt')
 valid=[r for r in rows if r['has_stick']];source=sorted({r['source'] for r in valid})
 gains=[np.mean([1-r['speed_after']/max(r['speed_before'],1e-9) for r in valid if r['source']==i]) for i in source]
 out=dict(sources=len(source),speed_reduction_fraction=ci(gains),sha256=sha(STORE/'physical_target_projected.pt'),
  scope='Training-only native shared-input t49 predictions. Four constrained latent steps; root/noncontact RMSE <=5 mm, bone delta <=10 mm, root/swing >=90%. This is target feasibility, not generation.')
 dump(HERE/'results/physical_target_projected.json',out);print(json.dumps(out))
if __name__=='__main__':main()
