"""Offline fixed-plan event and motion diagnostics. Geometric proxy labels are not truth."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,classify_contact_transitions,STICK,SLIDE
from models.foot_contact.inference import recover_world_joints
from utils.motion_process import recover_root_rot_pos
from utils.motion_process import qrot

def event_error(ref,pred):
 # Greedy one-to-one nearest same-direction event matching, including missing/extra events.
 errs=[];tp=0;nr=0;npred=0
 for a,b in zip(ref,pred):
  for direction in (1,-1):
   r=np.flatnonzero(np.diff(a.astype(int))==direction)+1
   p=np.flatnonzero(np.diff(b.astype(int))==direction)+1
   nr+=len(r);npred+=len(p);pairs=sorted((abs(int(x-y)),i,j) for i,x in enumerate(r) for j,y in enumerate(p))
   ri=set();pj=set()
   for d,i,j in pairs:
    if i in ri or j in pj:continue
    ri.add(i);pj.add(j);errs.append(min(d/20,.5));tp+=d<=2
   errs.extend([.5]*(len(r)-len(ri)+len(p)-len(pj)))
 return (float(np.mean(errs)) if errs else None,2*tp/(nr+npred) if nr+npred else None)

@torch.inference_mode()
def metrics(x,l,m,sd,g,s):
 j=recover_world_joints(x,l,m,sd);raw=x*sd+m
 quat,_=recover_root_rot_pos(raw)
 out=[]
 for i,n in enumerate(l.tolist()):
  a=j[i,:n,[7,8]].transpose(0,1).contiguous()
  t=j[i,:n,[10,11]].transpose(0,1).contiguous()
  pts=support_point_positions(a,t,g[i].reshape(2,6))
  st=s[i,:,:n];idx=support_indices(st)[...,None,None].expand(-1,-1,1,3)
  chosen=pts.gather(2,idx).squeeze(2)
  # Proxy uses fixed supplied geometry and minimum height of heel/pad/tip, with fixed thresholds.
  low=pts[...,1].min(-1).values
  grounded=(low.abs()<=.04)
  pad=pts[:,:,1];vel=torch.diff(pad,dim=1)[...,[0,2]].norm(dim=-1)*20
  proxy_stick=grounded.clone();proxy_stick[:,1:] &= vel<=.12
  ref=st!=0
  timing,f1=event_error(ref.numpy(),grounded.numpy())
  root=j[i,:n,0].clone();root[:,1]=0
  support=chosen.clone();support[...,1]=0
  relative=support-root[None]
  q=quat[i,:n]
  # Rotation contribution: carry the previous world-relative point by the change in root yaw.
  from utils.motion_process import qinv
  prev_local=qrot(q[None,:-1].expand(2,-1,-1),relative[:,:-1])
  rotated=qrot(qinv(q[None,1:]).expand(2,-1,-1),prev_local)
  rot=(rotated-relative[:,:-1])*20
  rel=(relative[:,1:]-rotated)*20
  rv=torch.diff(root,dim=0)*20
  sv=torch.diff(support,dim=1)*20
  tc=classify_contact_transitions(st[:,:-1],st[:,1:]);stick=tc==STICK;slide=tc==SLIDE
  def avg(v,mask):return float(v[mask].mean()) if mask.any() else None
  flat=(st==1)|(st==2)
  out.append(dict(contact_proxy_f1=float((2*(ref&grounded).sum()/((ref.sum()+grounded.sum()).clamp_min(1)))),
   event_error_s=timing,event_f1_100ms=f1,grounded_fraction=float(grounded.float().mean()),
   proxy_stick_fraction=float(proxy_stick.float().mean()),
   prescribed_contact_fraction=float(ref.float().mean()),
   root_component_m_s=avg(rv.norm(dim=-1)[None].expand_as(stick),stick),
   rotation_component_m_s=avg(rot.norm(dim=-1),stick),
   relative_component_m_s=avg(rel.norm(dim=-1),stick),
   cancellation_error_m_s=avg(sv.norm(dim=-1),stick),
   sliding_m_s=avg(sv.norm(dim=-1),slide),
   grounded_stick_cm_s=avg(sv.norm(dim=-1)*100,stick&grounded[:,1:]&grounded[:,:-1]),
   airborne_clearance_m=avg(chosen[...,1],st==0),
   penetration_max_m=float(torch.relu(-pts[...,1].min()).item())))
 return out
