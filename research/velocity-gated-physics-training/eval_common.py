"""Fixed-panel contact plans and source-level metrics for native generation."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from models.foot_contact.geometry import support_point_positions,foot_frame,flat_ankle_to_toe_angle
from models.foot_contact.semantics import support_indices,classify_contact_transitions,STICK,SLIDE,FREE
from models.foot_contact.inference import sample_text_geometry_and_states
from models.joint_objective import joint_posterior_terms
from train_physmard import motion_feet
from utils.motion_process import recover_from_ric
from vg_common import *
PANEL=Path(__file__).resolve().parents[2]/'research/historical-physical-evaluation/dev_panel_256.json'
REF='/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz'
EM='/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m'
def select():
 rows=json.loads(PANEL.read_text())['items']
 cats=('stationary','walking','running','jumping','dancing','other')
 return [r for cat in cats for r in sorted((r for r in rows if r['category']==cat),
           key=lambda r:hashlib.sha256(('velocity-gated-v1|'+r['motion_id']).encode()).hexdigest())[:3]]
def panel_data(device,mean,std):
 rows=select();ref=np.load(REF,allow_pickle=False)['normalized_motions']
 em=torch.tensor(np.load(Path(EM)/'eval_mean.npy'),device=device,dtype=torch.float32)
 es=torch.tensor(np.load(Path(EM)/'eval_std.npy'),device=device,dtype=torch.float32)
 ids=[int(r['panel_index']) for r in rows]
 x=(torch.tensor(ref[ids],device=device).float()*es+em-mean)/std
 lens=torch.tensor([int(r['frames'])//4*4 for r in rows],device=device)
 return rows,x,lens
@torch.no_grad()
def plans(model,post,x,lens,mean,std,caps,seednum):
 seed(seednum)
 ankle,toe=motion_feet(x,lens,mean,std);text=model.encode_text(caps)
 g,s,*_=joint_posterior_terms(post,ankle,toe,lens,text)
 b,_,f=s.shape
 tg,ts=sample_text_geometry_and_states(post,post.contact_prior,text,lens,f,
                                      generator=torch.Generator(device=x.device).manual_seed(seednum+1))
 shifted=s.clone();shuffled=s.clone();manual=s.clone();manual_shift=s.clone()
 for i,n in enumerate(lens.tolist()):
  offset=max(1,n//4)
  shifted[i,:,:offset]=s[i,:,:1];shifted[i,:,offset:n]=s[i,:,:n-offset]
  gen=torch.Generator(device=x.device).manual_seed(seednum+10+i)
  for side in range(2):shuffled[i,side,:n]=s[i,side,torch.randperm(n,device=x.device,generator=gen)]
  pattern=(1,2,3,5,0)
  for side in range(2):
   phase=(torch.arange(n,device=x.device)/n+(side*.5))%1
   bins=(phase*5).long().clamp_max(4)
   manual[i,side,:n]=torch.tensor(pattern,device=x.device)[bins]
   phase=(torch.arange(n,device=x.device)/n+side*.5-.25)%1
   manual_shift[i,side,:n]=torch.tensor(pattern,device=x.device)[(phase*5).long().clamp_max(4)]
 return dict(correct=(g,s),shifted=(g,shifted),shuffled=(g,shuffled),
             state_absent=(g,s),absent=(None,None),recorded=(g,s),text=(tg,ts),
             manual=(g,manual),manual_shifted=(g,manual_shift))
def measure(motion,geometry,states,length,mean,std):
 """Fixed target plans; speed-independent geometric grounding at 5 cm."""
 n=int(length);j=recover_from_ric((motion[None,:n]*std+mean).float(),22)[0]
 g=geometry.reshape(2,6);s=states[:,:n].long()
 ankle=j[:,[7,8]].transpose(0,1);toe=j[:,[10,11]].transpose(0,1)
 pts=support_point_positions(ankle,toe,g)
 idx=support_indices(s);chosen=pts.gather(2,idx[...,None,None].expand(-1,-1,1,3)).squeeze(2)
 h=chosen[...,1];dest=support_indices(s[:,1:])[...,None,None].expand(-1,-1,1,3)
 delta=(pts[:,1:].gather(2,dest)-pts[:,:-1].gather(2,dest)).squeeze(2)*20
 speed=torch.linalg.vector_norm(delta[...,(0,2)],dim=-1)
 tc=classify_contact_transitions(s[:,:-1],s[:,1:])
 grounded=(h[:,1:].abs()<.05)&(h[:,:-1].abs()<.05)
 air=s==0;contact=s!=0
 _,_,_,pitch=foot_frame(ankle,toe);pitch=pitch.squeeze(-1)
 flat=flat_ankle_to_toe_angle(g)[:,None]
 rootv=torch.diff(j[:,0,(0,2)],dim=0)*20
 footv=delta.transpose(0,1)[...,(0,2)]
 rel=footv-rootv[:,None,:]
 cancel=1-torch.linalg.vector_norm(footv,dim=-1)/(torch.linalg.vector_norm(rootv,dim=-1)[:,None]+torch.linalg.vector_norm(rel,dim=-1)).clamp_min(1e-8)
 relj=j-j[:,0:1];local=torch.diff(relj,dim=0)*20
 def avg(v,mask=None):
  if mask is not None:v=v[mask]
  return float(v.float().mean()) if v.numel() else None
 def episodes():
  vals=[]
  for side in range(2):
   mask=(tc[side]==STICK).cpu().numpy();start=0
   while start<len(mask):
    if not mask[start]:start+=1;continue
    end=start
    while end<len(mask) and mask[end]:end+=1
    vals.append(float(torch.linalg.vector_norm(chosen[side,end,(0,2)]-chosen[side,start,(0,2)]))*100)
    start=end
  return float(np.mean(vals)) if vals else None
 # Five-frame low-pass on horizontal support trajectories, excluding edge padding.
 xy=chosen[...,(0,2)].transpose(1,2)
 low=torch.nn.functional.avg_pool1d(xy,5,stride=1,padding=2,count_include_pad=False).transpose(1,2)
 lowv=torch.diff(low,dim=1)*20;high=chosen[...,(0,2)]-low
 predicted=h<.05
 timing=[]
 for side in range(2):
  target=(s[side]!=0).cpu().numpy();actual=predicted[side].cpu().numpy()
  for sign in (1,-1):
   a=np.where(np.diff(target.astype(int))==sign)[0];b=np.where(np.diff(actual.astype(int))==sign)[0]
   timing.extend(min(10,int(np.min(abs(b-x))))/20 if len(b) else .5 for x in a)
 return dict(stick_cm_s=avg(speed,tc==STICK)*100 if (tc==STICK).any() else None,
  grounded_speed_cm_s=avg(speed,grounded)*100 if grounded.any() else None,
  grounded_stick_cm_s=avg(speed,(tc==STICK)&grounded)*100 if ((tc==STICK)&grounded).any() else None,
  episode_displacement_cm=episodes(),drift_cm_s=avg(torch.linalg.vector_norm(lowv,dim=-1),tc==STICK)*100 if (tc==STICK).any() else None,
  jitter_cm=avg(torch.linalg.vector_norm(high,dim=-1)[...,1:],tc==STICK)*100 if (tc==STICK).any() else None,
  air_height_m=avg(h,air),air_clearance_rate=avg((h>.05).float(),air),
  contact_height_abs_m=avg(h.abs(),contact),pitch_error_rad=avg((pitch-flat).abs(),(s==1)|(s==2)),
  penetration_m=avg(torch.relu(-h)),contact_timing_s=float(np.mean(timing)) if timing else None,
  contact_height_agreement=avg((predicted==contact).float()),
  root_speed_m_s=avg(torch.linalg.vector_norm(rootv,dim=-1)),root_travel_m=float(torch.linalg.vector_norm(rootv,dim=-1).sum()/20),
  swing_speed_m_s=avg(speed,(s[:,:-1]==0)&(s[:,1:]==0)),slide_speed_m_s=avg(speed,tc==SLIDE),
  relative_support_speed_m_s=avg(torch.linalg.vector_norm(rel,dim=-1).transpose(0,1),grounded),
  root_energy_m2_s2=avg(rootv.square().sum(-1)),
  cancellation=avg(cancel.transpose(0,1),grounded),whole_body_speed_m_s=avg(torch.linalg.vector_norm(torch.diff(j,dim=0)*20,dim=-1)),
  amplitude_m=float(relj.square().mean().sqrt()),
  occupancy=[float((s==k).float().mean()) for k in range(7)])
