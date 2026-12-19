"""Fixed-plan physical observations in production units, with episode identifiers."""
import math
import numpy as np
import torch
from models.foot_contact.geometry import support_point_positions,foot_frame,flat_ankle_to_toe_angle
from models.foot_contact.semantics import support_indices,classify_contact_transitions,STICK,SLIDE,FREE
from models.foot_contact.inference import recover_world_joints

NAMES=['air_height','contact_height','flat_pitch','other_pitch','stick_vx','stick_vz',
       'slide_vx','slide_vz','free_vx','free_vz','stick_speed','slide_speed','free_speed']
def observations(x,l,mean,std,g,s,sc):
 """Return rows [source, residual index, episode, value, target mean, target SD].
 All inputs CPU. Velocity observations use destination support at both frames."""
 j=recover_world_joints(x,l,mean,std)
 out=[];movement=[]
 for i,n in enumerate(l.tolist()):
  a=j[i,:n,[7,8]].transpose(0,1).contiguous()
  t=j[i,:n,[10,11]].transpose(0,1).contiguous()
  gg=g[i].reshape(2,6);st=s[i,:,:n].long()
  pts=support_point_positions(a,t,gg)
  idx=support_indices(st)
  chosen=pts.gather(2,idx[...,None,None].expand(-1,-1,1,3)).squeeze(2)
  _,_,_,pitch=foot_frame(a,t);pitch=pitch.squeeze(-1)
  flat=flat_ankle_to_toe_angle(gg)[:,None].expand_as(pitch)
  dest=support_indices(st[:,1:])[...,None,None].expand(-1,-1,1,3)
  v=(pts[:,1:].gather(2,dest)-pts[:,:-1].gather(2,dest)).squeeze(2)*20
  tc=classify_contact_transitions(st[:,:-1],st[:,1:])
  vals=[]
  def add(code,v,mask,mu,sd):
   for side in range(2):
    mask1=mask[side].numpy();arr=v[side].numpy()
    mm=np.broadcast_to(np.asarray(mu if np.isscalar(mu) else mu[side]),arr.shape)
    ss=float(sd)
    ep=np.cumsum(np.r_[True,~mask1[:-1]])+side*10000
    if mask1.any():
     vals.append(np.column_stack([np.full(mask1.sum(),i),np.full(mask1.sum(),code),
       ep[mask1],arr[mask1],mm[mask1],np.full(mask1.sum(),ss)]))
  add(0,chosen[...,1],st==0,sc['air_height_mean'],sc['air_height_sd'])
  add(1,chosen[...,1],st!=0,0.,sc['contact_height_sd'])
  flatmask=(st==1)|(st==2)
  add(2,pitch,flatmask,flat.numpy(),sc['flat_pitch_sd'])
  add(3,pitch,~flatmask,sc['other_pitch_mean'],sc['other_pitch_sd'])
  for k,label in enumerate(('stick','slide','free')):
   sig=sc[label+'_speed_sd'];mask=tc==k
   add(4+2*k,v[...,0],mask,0.,sig);add(5+2*k,v[...,2],mask,0.,sig)
   mag=torch.linalg.vector_norm(v[...,[0,2]],dim=-1)
   add(10+k,mag,mask,sig*math.sqrt(math.pi/2),sig*math.sqrt((4-math.pi)/2))
  out.append(np.concatenate(vals) if vals else np.empty((0,6)))
  root=torch.diff(j[i,:n,0][:,[0,2]],dim=0)*20
  support=v[...,[0,2]]
  rel=support-root[None]
  cancellation=1-torch.linalg.vector_norm(support,dim=-1)/(torch.linalg.vector_norm(root,dim=-1)[None]+torch.linalg.vector_norm(rel,dim=-1)).clamp_min(1e-8)
  speed=torch.linalg.vector_norm(support,dim=-1)
  eps=[]
  for side in range(2):
   mask=(tc[side]==STICK).numpy();beg=0
   while beg<len(mask):
    if not mask[beg]:beg+=1;continue
    end=beg+1
    while end<len(mask) and mask[end]:end+=1
    eps.append(float(torch.linalg.vector_norm((chosen[side,end]-chosen[side,beg])[[0,2]])))
    beg=end
  air=(st[:,:-1]==0)&(st[:,1:]==0)
  def avg(z,mask):return float(z[mask].mean()) if mask.any() else None
  d=torch.diff(j[i,:n],dim=0)*20
  jerk=torch.diff(j[i,:n],n=3,dim=0)*8000
  movement.append(dict(stick_cm_s=avg(speed*100,tc==STICK),slide_m_s=avg(speed,tc==SLIDE),
   episode_cm=float(np.mean(eps)*100) if eps else None,root_travel_m=float(torch.linalg.vector_norm(root,dim=-1).sum()/20),
   root_speed=float(torch.linalg.vector_norm(root,dim=-1).mean()),swing_speed=avg(speed,air),
   cancellation=avg(cancellation,tc==STICK),body_speed=float(torch.linalg.vector_norm(d,dim=-1).mean()),
   jerk=float(torch.linalg.vector_norm(jerk,dim=-1).mean()),
   air_clearance=avg((chosen[...,1]>.05).float(),st==0),penetration=float(torch.relu(-chosen[...,1]).mean()),
   contact_height=avg(chosen[...,1].abs(),st!=0)))
 return np.concatenate(out),movement

def save_observations(path,x,l,m,sd,g,s,sc,source_indices=None):
 vals,movement=observations(x.cpu(),l.cpu(),m.cpu(),sd.cpu(),g.cpu(),s.cpu(),sc)
 if source_indices is not None:
  vals[:,0]=np.asarray(source_indices)[vals[:,0].astype(int)]
 np.savez_compressed(path,observations=vals.astype('float32'))
 return movement
