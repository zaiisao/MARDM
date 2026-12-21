"""Unchanged metric definitions from ac6da9c native generation evaluation."""
import numpy as np
import torch
from models.foot_contact.geometry import support_point_positions,foot_frame,flat_ankle_to_toe_angle
from models.foot_contact.semantics import classify_contact_transitions,STICK,SLIDE,support_indices
BONES=[(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(7,10),(8,11),
       (9,12),(9,13),(9,14),(12,15),(13,16),(14,17),(16,18),(17,19),(18,20),(19,21)]

def events(a,b):
    nr=npred=tp=0;errs=[]
    for aa,bb in zip(a,b):
        for direct in (1,-1):
            r=np.flatnonzero(np.diff(aa.astype(int))==direct)+1
            p=np.flatnonzero(np.diff(bb.astype(int))==direct)+1
            nr+=len(r);npred+=len(p);ri=set();pi=set()
            for d,i,j in sorted((abs(int(x-y)),i,j) for i,x in enumerate(r) for j,y in enumerate(p)):
                if i in ri or j in pi:continue
                ri.add(i);pi.add(j);tp+=d<=2;errs.append(min(d/20,.5))
            errs.extend([.5]*(len(r)+len(p)-len(ri)-len(pi)))
    return (2*tp/(nr+npred) if nr+npred else None,float(np.mean(errs)) if errs else None)

def metrics(world,geom,states,sc):
    # One unpadded source, states [2,T]. All physical tests use supplied plans.
    L=len(world);a=world[:,[7,8]].transpose(0,1);t=world[:,[10,11]].transpose(0,1)
    pts=support_point_positions(a,t,geom.reshape(2,6))
    idx=support_indices(states)
    chosen=pts.gather(2,idx[...,None,None].expand(-1,-1,1,3)).squeeze(2)
    dst=idx[:,1:,None,None].expand(-1,-1,1,3)
    vel=(pts[:,1:].gather(2,dst)-pts[:,:-1].gather(2,dst)).squeeze(2)[...,[0,2]]*20
    speed=vel.norm(dim=-1);tc=classify_contact_transitions(states[:,:-1],states[:,1:])
    height=chosen[...,1];low=pts[...,1].min(-1).values
    grounded=low.abs()<=.04;proxy_stick=grounded[:,1:] & grounded[:,:-1] & (speed<=.12)
    stick=tc==STICK;slide=tc==SLIDE;air=states==0;contact=~air
    def avg(v,mask):return float(v[mask].mean()) if mask.any() else None
    onset,terr=events(contact.cpu().numpy(),grounded.cpu().numpy())
    ref_stick=(states[:,1:]>0)&(states[:,1:]%2==1)
    stick_f1=float(2*(ref_stick&proxy_stick).sum()/(ref_stick.sum()+proxy_stick.sum()).clamp_min(1))
    _,_,_,pitch=foot_frame(a,t);pitch=pitch[...,0]
    flat=(states==1)|(states==2)
    fp=flat_ankle_to_toe_angle(geom.reshape(2,6))[:,None]
    pres=pitch-torch.where(flat,fp,torch.full_like(pitch,sc['other_pitch_mean']))
    root=world[:,0].clone();root[:,1]=0
    bodyv=torch.diff(world,dim=0)*20
    bone=torch.stack([(world[:,i]-world[:,j]).norm(dim=-1) for i,j in BONES],-1)
    drifts=[]
    for foot in range(2):
        m=stick[foot].cpu().numpy();start=0
        while start<len(m):
            if not m[start]:start+=1;continue
            end=start+1
            while end<len(m) and m[end]:end+=1
            drifts.append(float((chosen[foot,end,[0,2]]-chosen[foot,start,[0,2]]).norm()*100))
            start=end
    htarget=torch.where(air,torch.full_like(height,sc['air_height_mean']),torch.zeros_like(height))
    return dict(stick_cm_s=avg(speed*100,stick),slide_cm_s=avg(speed*100,slide),
      stick_episode_drift_cm=float(np.mean(drifts)) if drifts else None,
      penetration_cm=float(torch.relu(-pts[...,1]).mean()*100),
      contact_height_abs_cm=avg(height.abs()*100,contact),air_clearance_cm=avg(height*100,air),
      pitch_abs_error_rad=float(pres.abs().mean()),height_residual_rms_cm=float((height-htarget).square().mean().sqrt()*100),
      contact_event_f1_100ms=onset,event_error_s=terr,stick_proxy_f1=stick_f1,
      unnecessary_ground_events=int((torch.diff(grounded.int(),dim=1)!=0).sum()),
      root_speed_m_s=float(torch.diff(root,dim=0).norm(dim=-1).mean()*20),
      root_travel_m=float(torch.diff(root,dim=0).norm(dim=-1).sum()),
      swing_speed_m_s=avg(speed,(air[:,1:]&air[:,:-1])),
      body_speed_m_s=float(bodyv.norm(dim=-1).mean()),
      jerk_m_s3=float(torch.diff(world,n=3,dim=0).norm(dim=-1).mean()*8000),
      bone_length_sd_m=float(bone.std(dim=0).mean()),
      grounding_adherence=float((grounded==contact).float().mean()),
      airborne_adherence=avg((~grounded).float(),air),
      sticking_adherence=avg(proxy_stick.float(),ref_stick),
      velocity_residual_rms_cm_s=float(speed.square().mean().sqrt()*100))

def plans(st,lens):
    shift=st.clone();swap=st.flip(1);slide=st.clone()
    for j,L in enumerate(lens.tolist()):
        shift[j,:,:L]=st[j,:,:L].roll(12,-1)
    slide=torch.where(st==0,st,torch.where(st%2==1,st+1,st-1))
    return dict(correct=st,shifted=shift,side_swapped=swap,slide_swapped=slide)

def grounded(world,g):
    pts=support_point_positions(world[:,[7,8]].transpose(0,1),world[:,[10,11]].transpose(0,1),g.reshape(2,6))
    return pts[...,1].min(-1).values.abs()<=.04

def direction(w0,w1,g,s0,s1):
    a=(s1>0).float()-(s0>0).float()
    if not a.any():return None
    b=grounded(w1,g).float()-grounded(w0,g).float()
    return float((a*b).sum()/a.square().sum())

def slide_direction(w0,w1,g,s0,s1):
    a=classify_contact_transitions(s0[:,:-1],s0[:,1:])
    b=classify_contact_transitions(s1[:,:-1],s1[:,1:])
    change=((b==SLIDE).float()-(a==SLIDE).float())
    if not change.any():return None
    def speed(w):
        pts=support_point_positions(w[:,[7,8]].transpose(0,1),w[:,[10,11]].transpose(0,1),g.reshape(2,6))
        ix=support_indices(s0[:,1:])[...,None,None].expand(-1,-1,1,3)
        v=(pts[:,1:].gather(2,ix)-pts[:,:-1].gather(2,ix)).squeeze(2)
        return v[...,[0,2]].norm(dim=-1)*2000
    return float(((speed(w1)-speed(w0))*change).sum()/change.square().sum())
