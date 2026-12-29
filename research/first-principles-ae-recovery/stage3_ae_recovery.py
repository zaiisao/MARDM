#!/usr/bin/env python3
"""Stage 3 native-coordinate control and Stage 4 frozen-native-AE recovery."""
import argparse, csv, json, hashlib, pathlib, sys
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

ROOT=pathlib.Path(__file__).resolve().parents[2]
FPS=20.; DT=1/FPS; C=0.0003890523122530724; VAR=.01416739659238634
SCALES={'air_height_mean':.12672114372253418,'air_height_sd':.07805517315864563,'contact_height_sd':.020287618041038513,'flat_pitch_sd':.0940244197845459,'other_pitch_mean':-.5634639263153076,'other_pitch_sd':.322563230991935,'stick_speed_sd':.032643504440784454,'slide_speed_sd':.20922277867794037,'free_speed_sd':.6380796432495117}
# Override with exact repository values after reading training.json.

def source_id(s): return str(s)[1:] if str(s).startswith('M') else str(s)
def stick_edge(a,b): return a==b and a in (1,3,5)
def episodes(states,n):
    # earliest six-edge run where target sticks and opposite foot is AIR at both endpoints
    candidates=[]
    for side in (0,1):
        ok=np.array([stick_edge(int(states[side,t]),int(states[side,t+1])) and states[1-side,t]==0 and states[1-side,t+1]==0 for t in range(n-1)])
        for start in range(max(0,n-6)):
            if ok[start:start+6].all(): candidates.append((start,side))
    return min(candidates) if candidates else None

def select_archived(ids,lens,states):
    kept={}
    for i,(mid,n) in enumerate(zip(ids,lens)):
        e=episodes(states[i],int(n)); key=source_id(mid)
        if e is not None and key not in kept: kept[key]=(i,e)
    return kept

def inv_softplus(x): return np.log(np.expm1(x))
def make_likelihood(device):
    from models.foot_contact.likelihood import ObservationLikelihood
    m=ObservationLikelihood().to(device)
    with torch.no_grad():
        m.raw_air_mean.fill_(inv_softplus(SCALES['air_height_mean']-1e-4));m.raw_air_sd.fill_(inv_softplus(SCALES['air_height_sd']-1e-4));m.raw_contact_sd.fill_(inv_softplus(SCALES['contact_height_sd']-1e-4));m.raw_flat_pitch_sd.fill_(inv_softplus(SCALES['flat_pitch_sd']-1e-4));m.other_pitch_mean.fill_(SCALES['other_pitch_mean']);m.raw_other_pitch_sd.fill_(inv_softplus(SCALES['other_pitch_sd']-1e-4));m.raw_stick_sd.fill_(inv_softplus(SCALES['stick_speed_sd']-1e-4));m.raw_slide_increment.fill_(inv_softplus(SCALES['slide_speed_sd']-SCALES['stick_speed_sd']-1e-4));m.raw_free_increment.fill_(inv_softplus(SCALES['free_speed_sd']-SCALES['slide_speed_sd']-1e-4))
    m.eval().requires_grad_(False);return m

def viterbi_plans(ric,lens,geometry,mean,std,device):
    from models.foot_contact.likelihood import ObservationLikelihood
    from utils.motion_process import recover_from_ric
    model=make_likelihood(device); out=[]
    with torch.no_grad():
      for i,n0 in enumerate(lens):
        n=int(n0); x=torch.as_tensor(ric[i:i+1,:n],device=device); w=recover_from_ric(x,22)
        ankle=w[:,:,[7,8]].transpose(1,2).reshape(2,n,3);toe=w[:,:,[10,11]].transpose(1,2).reshape(2,n,3)
        geom=torch.as_tensor(geometry,device=device).reshape(2,6)
        frame,edge=model.compatibility(ankle[None].reshape(1,2,n,3),toe[None].reshape(1,2,n,3),geom[None].expand(2,-1),[n]) if False else (None,None)
        paths=[]
        for side in range(2):
          f,e=model.compatibility(ankle[side:side+1],toe[side:side+1],geom[side:side+1],[n]);f=f[0].cpu().numpy();e=e[0].cpu().numpy()
          dp=f[0]-np.log(7); back=np.zeros((n,7),np.int64)
          for t in range(1,n):
            scores=dp[:,None]+e[t-1]
            back[t]=scores.argmax(0);dp=f[t]+scores.max(0)
          path=np.zeros(n,np.int64);path[-1]=dp.argmax()
          for t in range(n-1,0,-1):path[t-1]=back[t,path[t]]
          paths.append(path)
        a=np.zeros((2,196),np.int8);a[:,:n]=np.asarray(paths);out.append(a)
    return np.stack(out)

def to_local_xz(v,a):
    # HumanML3D stores a quaternion [cos(a), 0, sin(a), 0]; use the exact
    # project qrot convention instead of an assumed full-angle yaw formula.
    from utils.motion_process import qrot
    a=np.asarray(a);q=torch.zeros((len(a),4),dtype=torch.float32);q[:,0]=torch.from_numpy(np.cos(a));q[:,2]=torch.from_numpy(np.sin(a))
    v=torch.as_tensor(v,dtype=torch.float32);vv=torch.zeros((len(a),3),dtype=torch.float32);vv[:,0]=v[:,0];vv[:,2]=v[:,1]
    z=qrot(q,vv).numpy();return z[:,[0,2]]
def to_world_xz(v,a):
    from utils.motion_process import qrot,qinv
    a=np.asarray(a);q=torch.zeros((len(a),4),dtype=torch.float32);q[:,0]=torch.from_numpy(np.cos(a));q[:,2]=torch.from_numpy(np.sin(a))
    v=torch.as_tensor(v,dtype=torch.float32);vv=torch.zeros((len(a),3),dtype=torch.float32);vv[:,0]=v[:,0];vv[:,2]=v[:,1]
    z=qrot(qinv(q),vv).numpy();return z[:,[0,2]]
def yaw_from_ric(x):
    a=np.zeros(len(x));a[1:]=np.cumsum(x[:-1,0]);return a

def make_corruption(ric,n,states,side,episode,kind,sign):
    from utils.motion_process import recover_root_rot_pos,recover_from_ric
    x=ric[:n].copy();w=recover_from_ric(torch.tensor(x[None],dtype=torch.float32),22)[0].numpy();start,foot=episode
    if kind=='clean': return x.copy(),np.array([1.,0.])
    root=w[:,0,[0,2]];disp=root[start+6]-root[start];u=disp/(np.linalg.norm(disp)+1e-12) if np.linalg.norm(disp)>1e-8 else np.array([1.,0.]);inc=sign*.01*u
    jitter=np.array([1,-1,1,-1,1,-1],float)
    delta=np.zeros((6,2));delta[:]=inc*(jitter[:,None] if kind.endswith('jitter') else 1.)
    out=x.copy();q,_=recover_root_rot_pos(torch.tensor(x[None],dtype=torch.float32));q=q[0].numpy()
    if kind.startswith('root'):
      # RIC displacement channels at frame t encode the transition t->t+1;
      # recover_root_rot_pos rotates this increment at destination t+1.
      for k in range(6): out[start+k,1:3]+=to_local_xz(delta[k:k+1],yaw_from_ric(x)[start+k+1:start+k+2])[0]
    else:
      off=np.concatenate([np.zeros((1,2)),np.cumsum(delta,axis=0)],axis=0);off-=off.mean(0)
      # Carry endpoint offsets over adjacent persistent target-foot sticking edges.
      lo=start;hi=start+6
      while lo>0 and stick_edge(int(states[foot,lo-1]),int(states[foot,lo])):lo-=1
      while hi<n-1 and stick_edge(int(states[foot,hi]),int(states[foot,hi+1])):hi+=1
      offs=np.zeros((n,2));offs[lo:start+1]=off[0];offs[start:start+7]=off;offs[start+6:hi+2]=off[-1]
      yaw=yaw_from_ric(x)
      for t in range(lo,min(hi+2,n)):
        loc=to_local_xz(offs[t:t+1],yaw[t:t+1])[0]
        for j in ((7,10) if foot==0 else (8,11)):
          ix=4+(j-1)*3;out[t,ix]+=loc[0];out[t,ix+2]+=loc[1]
    return out, u

def get_geometry():
    from models.foot_contact.geometry import load_support_geometry
    g=load_support_geometry();return np.stack([g[s]['mean'] for s in ('left','right')]).astype(np.float32)

def support_points_world(w,geometry,length=None):
    from models.foot_contact.geometry import foot_measurements
    x=torch.as_tensor(w,dtype=torch.float32);g=torch.as_tensor(geometry,dtype=torch.float32)
    ankle=x[:,[7,8]].transpose(0,1);toe=x[:,[10,11]].transpose(0,1)
    # A collapsed decoded ankle-toe segment has no defined pitch/support frame.
    # Keep its actual joint positions for all position metrics, and use the
    # nearest valid segment direction only for geometry-derived metrics.
    for side in range(2):
      d=toe[side]-ankle[side];bad=torch.linalg.vector_norm(d,dim=-1)<1e-6
      valid=torch.where(~bad)[0]
      if valid.numel(): toe[side,bad]=ankle[side,bad]+d[valid[0]]
      else: toe[side,bad]=ankle[side,bad]+torch.tensor([1.,0.,0.])
    if length is not None and length < x.shape[0]:
      ankle[length:]=ankle[length-1:length];toe[length:]=toe[length-1:length]
    points,pitch,flat=foot_measurements(ankle,toe,g)
    return points.numpy(),pitch.numpy(),flat.numpy()

def prescribed_support_velocity(points,states,n):
    d=points[:,:n-1]-points[:,1:n]
    idx=np.where(states[:,1:n]>=5,2,1)
    return np.take_along_axis(d,idx[:,:,None,None],axis=2).squeeze(2)*(-FPS)

def motion_metrics(w,ref,states,ep,n):
    geom=get_geometry();pts,pitch,flat=support_points_world(w,geom,n);pt0,_,_=support_points_world(ref,geom,n)
    start,side=ep;vv=np.diff(w,axis=0)*FPS;vr=np.diff(w[:,0][:,[0,2]],axis=0)*FPS
    rel=w-w[:,0:1];rvel=np.diff(rel,axis=0)*FPS
    e=np.arange(n-1);st=np.array([stick_edge(int(states[side,t]),int(states[side,t+1])) for t in e]);slide=np.array([states[side,t]>0 and states[side,t+1]>0 and not stick_edge(int(states[side,t]),int(states[side,t+1])) and (int(states[side,t])-1)//2==(int(states[side,t+1])-1)//2 for t in e]);air=(states[side,:n-1]==0)&(states[side,1:n]==0)
    target=np.arange(start,start+6);sup=np.stack([pts[f,np.arange(n),np.where(states[f,:n]>=5,2,1)] for f in range(2)]);svel=np.diff(sup,axis=1)*FPS
    clean_sup=np.stack([pt0[f,np.arange(n),np.where(states[f,:n]>=5,2,1)] for f in range(2)]);csvel=np.diff(clean_sup,axis=1)*FPS
    d=w-ref;dv=np.diff(d,axis=0)*FPS;out={}
    def rms(x):return float(np.sqrt(np.mean(np.square(x)))) if np.size(x) else float('nan')
    out['world_pos_rmse_all']=rms(d[:n]);out['world_vel_rmse_h_all']=rms(dv[:n-1][:,:,[0,2]])
    out['root_vel_rmse_h_all']=rms(dv[:n-1,0][:,[0,2]])
    out['root_traj_rmse_h']=rms(d[:n,0][:,[0,2]]);out['root_endpoint_error_h']=float(np.linalg.norm(d[n-1,0,[0,2]]))
    out['root_path_m']=float(np.linalg.norm(np.diff(w[:n,0][:,[0,2]],axis=0),axis=-1).sum());out['root_path_change_m']=out['root_path_m']-float(np.linalg.norm(np.diff(ref[:n,0][:,[0,2]],axis=0),axis=-1).sum())
    out['root_relative_joint_speed_m_s']=rms(rvel[:n-1,:, [0,2]]);out['root_relative_joint_vel_rmse_h']=rms(np.diff(d[:n]-d[:n,0:1],axis=0)[..., [0,2]])
    out['target_stick_support_speed_m_s']=float(np.linalg.norm(svel[side,target][:,[0,2]],axis=-1).mean());out['target_stick_drift_m']=float(np.linalg.norm(sup[side,start+6,[0,2]]-sup[side,start,[0,2]]))
    out['target_stick_support_speed_rms_m_s']=float(np.sqrt(np.mean(np.sum(svel[side,target][:,[0,2]]**2,axis=-1))))
    out['target_stick_jitter_m_s2']=rms(np.diff(svel[side,target][:,[0,2]],axis=0)*FPS) if len(target)>1 else float('nan')
    out['target_support_height_m']=float(np.mean(sup[side,target+1,1]));out['penetration_m']=float(np.maximum(0,-pts[:,:n,:,1].min(axis=(0,2))).mean())
    out['target_stick_clean_velocity_error_m_s']=rms((svel[side,target]-csvel[side,target])[:,[0,2]])
    out['slide_support_speed_m_s']=float(np.linalg.norm(svel[side,:len(slide)][slide][:,[0,2]],axis=-1).mean()) if slide.any() else float('nan')
    joints=[7,10] if side==0 else [8,11]
    out['air_foot_speed_m_s']=float(np.linalg.norm(np.diff(w[:n,joints,:][:,:,[0,2]],axis=0)*FPS,axis=-1)[air].mean()) if air.any() else float('nan')
    out['opposite_air_joint_vel_change_m_s']=rms(dv[:n-1, [7,10] if side==0 else [8,11]][:,:, [0,2]])
    out['upper_body_pos_change_m']=rms(d[:n,13:]);out['outside_interval_max_excursion_m']=float(np.linalg.norm(d[np.r_[0:max(0,start-3),min(n,start+10):n]],axis=-1).max()) if n>start+10 else float('nan')
    # fixed HumanML3D parent-child edges from the project kinematic tree
    from utils.motion_process import t2m_kinematic_chain
    bones=[(a,b) for chain in t2m_kinematic_chain for a,b in zip(chain[:-1],chain[1:])]
    bl=np.stack([np.linalg.norm(w[:n,a]-w[:n,b],axis=-1) for a,b in bones],axis=-1);bl0=np.stack([np.linalg.norm(ref[:n,a]-ref[:n,b],axis=-1) for a,b in bones],axis=-1)
    out['bone_length_rmse_mm']=rms((bl-bl0))*1000;out['bone_temporal_sd_mm']=float(np.std(bl,axis=0).mean()*1000)
    lengths=np.linalg.norm(w[:n,[10,11]]-w[:n,[7,8]],axis=-1);out['degenerate_foot_frames']=int((lengths<1e-6).sum())
    return out

def run_ae_panel(rows,ric,lens,ids,states,mean,std,device,checkpoint,out):
    from models.AE import AE_models
    from utils.motion_process import recover_from_ric
    ae=AE_models['AE_Model'](input_width=67).to(device);ck=torch.load(checkpoint,map_location=device,weights_only=False);ae.load_state_dict(ck['ae']);ae.eval().requires_grad_(False)
    records=[];floor=[];prop=[];torch.set_num_threads(4);mean_t=torch.as_tensor(mean,device=device);std_t=torch.as_tensor(std,device=device)
    def decode(arr,length):
      # The archived RIC stores raw zero padding; restore the AE contract by
      # zeroing standardized padding after normalization.
      xt=torch.as_tensor((arr-mean)/std,device=device,dtype=torch.float32)
      xt[:,length:]=0.
      with torch.no_grad(): z=ae.encode(xt); y=ae.decode(z)*std_t+mean_t
      return z.detach(),y.detach().cpu().numpy()
    for pidx, (panel,states) in enumerate(rows):
      for sid,(i,ep) in panel.items():
        n=int(lens[i]);st=states[i,:,:n];clean=ric[i]
        _,yclean=decode(clean[None],n);wclean=recover_from_ric(torch.as_tensor(clean[None]),22)[0].numpy();wae=recover_from_ric(torch.as_tensor(yclean),22)[0].numpy()
        fm=motion_metrics(wae,wclean,st,ep,n);floor.append({'panel':'archived' if pidx==0 else 'diagnostic','source':sid,'row':i,'length':n,'start':ep[0],'side':ep[1],**fm})
        for kind in ('foot_drift','root_drift','foot_jitter','root_jitter'):
          for sign in (-1,1):
            xc,_=make_corruption(clean[:n],n,st,ep[1],ep,kind,sign);pad=np.zeros_like(clean);pad[:n]=xc
            _,ycor=decode(pad[None],n);wc=recover_from_ric(torch.as_tensor(xc[None]),22)[0].numpy();wcor=recover_from_ric(torch.as_tensor(ycor),22)[0].numpy()
            partner=('foot_' if kind.startswith('root_') else 'root_')+kind.split('_',1)[1]
            xp,_=make_corruption(clean[:n],n,st,ep[1],ep,partner,sign);ppad=np.zeros_like(clean);ppad[:n]=xp
            _,yp=decode(ppad[None],n);wp=recover_from_ric(torch.as_tensor(yp),22)[0].numpy()
            # Validate the matched source corruption in recovered world support velocity.
            pts0,_,_=support_points_world(wclean,get_geometry(),n);ptsc,_,_=support_points_world(wc,get_geometry(),n);ptsa,_,_=support_points_world(wae,get_geometry(),n);ptsb,_,_=support_points_world(wcor,get_geometry(),n);ptsp,_,_=support_points_world(wp,get_geometry(),n)
            q=ep[1]
            # Same destination-frame support-point gather as horizontal_support_velocities.
            v0=prescribed_support_velocity(pts0,st,n)[q];vc=prescribed_support_velocity(ptsc,st,n)[q];vp=prescribed_support_velocity(ptsp,st,n)[q];va=prescribed_support_velocity(ptsa,st,n)[q];vb=prescribed_support_velocity(ptsb,st,n)[q]
            target=np.arange(ep[0],ep[0]+6)
            before=motion_metrics(wcor,wae,st,ep,n)
            # input and encoded corruption spread, measured by region and temporal range
            delta_in=wc-wclean[:n];delta_ae=wcor[:n]-wae[:n];outside=np.r_[0:max(0,ep[0]-3),min(n,ep[0]+10):n]
            rec={'panel':'archived' if pidx==0 else 'diagnostic','source':sid,'row':i,'length':n,'side':q,'start':ep[0],'kind':kind,'sign':sign,'pre_ae_corruption_stick_rms_m_s':float(np.sqrt(np.mean(np.sum((vc-v0)[target][:,[0,2]]**2,axis=-1)))),'post_ae_corruption_stick_rms_m_s':float(np.sqrt(np.mean(np.sum((vb-va)[target][:,[0,2]]**2,axis=-1)))),'ae_root_shift_rms_m':float(np.sqrt(np.mean(np.sum(delta_ae[:n,0,[0,2]]**2,axis=-1)))),'ae_target_foot_shift_rms_m':float(np.sqrt(np.mean(np.sum(delta_ae[:n,[7,10] if q==0 else [8,11]][:,:,[0,2]]**2,axis=-1)))),'ae_opposite_foot_shift_rms_m':float(np.sqrt(np.mean(np.sum(delta_ae[:n,[8,11] if q==0 else [7,10]][:,:,[0,2]]**2,axis=-1)))),'ae_upper_body_shift_rms_m':float(np.sqrt(np.mean(delta_ae[:n,13:]**2))),'ae_outside_max_shift_m':float(np.linalg.norm(delta_ae[outside],axis=-1).max()) if len(outside) else float('nan'),**before}
            prop.append(rec)
    for name,data in [('ae_floor.csv',floor),('ae_corruption_propagation.csv',prop)]:
      with open(out/name,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)

def validate_matched_injections(panels,ric,lens,out):
    from utils.motion_process import recover_from_ric
    rec=[]
    for label,sel,states in panels:
      for sid,(i,ep) in sel.items():
        n=int(lens[i]);clean=ric[i,:n];st=states[i,:,:n];base=recover_from_ric(torch.tensor(clean[None]),22)[0].numpy();p0,*_=support_points_world(base,get_geometry(),n);v0=prescribed_support_velocity(p0,st,n)[ep[1]];edges=np.arange(ep[0],ep[0]+6)
        for family in ('drift','jitter'):
          for sign in (-1,1):
            vals=[]
            for source in ('foot','root'):
              c,_=make_corruption(clean,n,st,ep[1],ep,source+'_'+family,sign);w=recover_from_ric(torch.tensor(c[None]),22)[0].numpy();pts,*_=support_points_world(w,get_geometry(),n);v=prescribed_support_velocity(pts,st,n)[ep[1]];vals.append(v)
            err=np.max(np.abs((vals[0]-vals[1])[edges][:,[0,2]]));mag=np.linalg.norm((vals[0]-v0)[edges][:,[0,2]],axis=-1)
            rec.append({'panel':label,'source':sid,'kind':family,'sign':sign,'max_root_foot_vector_error_m_s':float(err),'injected_velocity_rms_m_s':float(np.sqrt(np.mean(mag**2))),'target_edges':6})
    with open(out/'corruption_validation.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=rec[0]);w.writeheader();w.writerows(rec)

def optimize_panel(label,selection,states_all,ric,lens,mean,std,ae_path,device,out,steps=100):
    from models.AE import AE_models
    from models.physical_likelihood import physical_nll
    from utils.motion_process import recover_from_ric
    from models.foot_contact.likelihood import ObservationLikelihood
    ids=[(sid,i,ep) for sid,(i,ep) in selection.items()];B=len(ids);T=196;mean_t=torch.as_tensor(mean,device=device);std_t=torch.as_tensor(std,device=device)
    clean=np.stack([ric[i] for sid,i,ep in ids]);length=np.array([int(lens[i]) for sid,i,ep in ids]);states=np.stack([states_all[i] for sid,i,ep in ids]).astype(np.int64);episodes=[ep for sid,i,ep in ids]
    cases=[('clean',0)] + [(k,s) for k in ('foot_drift','root_drift','foot_jitter','root_jitter') for s in (-1,1)]
    ck=torch.load(ae_path,map_location=device,weights_only=False);ae=AE_models['AE_Model'](input_width=67).to(device);ae.load_state_dict(ck['ae']);ae.eval().requires_grad_(False)
    obs=make_likelihood(device);geom=torch.as_tensor(np.repeat(get_geometry()[None],B,axis=0),device=device)
    feature=[1,2,22,24,25,27,31,33,34,36];sigt=.01
    latent_std=None
    rows=[];traj=[]
    def encode_native(x):
      xx=torch.as_tensor((x-mean)/std,device=device,dtype=torch.float32);xx[torch.arange(T,device=device)[None]>=torch.as_tensor(length,device=device)[:,None]]=0
      with torch.no_grad(): z=ae.encode(xx);y=ae.decode(z)*std_t+mean_t
      return z.detach(),y.detach()
    clean_world=recover_from_ric(torch.as_tensor(clean,device=device),22).detach().cpu().numpy()
    init_metric_ref=None
    for kind,sign in cases:
      corrupted=clean.copy()
      if kind!='clean':
        for j,(sid,i,ep) in enumerate(ids):corrupted[j,:length[j]],_=make_corruption(clean[j,:length[j]],int(length[j]),states[j,:,:length[j]],ep[1],ep,kind,sign)
      z0,xae=encode_native(corrupted);zclean,_=encode_native(clean)
      if latent_std is None: latent_std=zclean.std(dim=(0,2),keepdim=True).clamp_min(1e-3)
      xae_np=xae.detach().cpu().numpy();winit=recover_from_ric(xae.detach(),22).cpu().numpy()
      # Defined proximal metric: root displacement x/z plus ankle/toe x/z in native RIC,
      # 10 mm independent Gaussian coordinates; all other decoder coordinates remain free.
      ref0=torch.as_tensor(xae_np,device=device);oracle=torch.as_tensor(clean,device=device)
      valid=torch.arange(T,device=device)[None,:]<torch.as_tensor(length,device=device)[:,None]
      proxmask=valid[:,:,None].float();
      valid_tokens=torch.arange(z0.shape[-1],device=device)[None,:] < torch.div(torch.as_tensor(length,device=device)+3,4,rounding_mode='floor')[:,None]
      localmask=torch.zeros_like(valid_tokens)
      for j,ep in enumerate(episodes):
        lo=max(0,ep[0]//4);hi=min(z0.shape[-1],(ep[0]+6)//4+1);localmask[j,lo:hi]=True
      masks={'all':valid_tokens[:,None,:].float().expand(-1,512,-1),'local':localmask[:,None,:].float().expand(-1,512,-1)}
      specs=[('noopt','none','all'),('prox_only','prox','all'),('physical_only','phys','all'),('prox_full_physics','prox_phys','all'),('prox_velocity_only','prox_vel','all'),('prox_velocity_local_tokens','prox_vel','local'),('latent_proximity_full_physics','latent_phys','all'),('oracle_clean_proximity_full_physics','oracle_phys','all'),('oracle_clean_reconstruction_only','oracle_only','all')]
      for name,method,where in specs:
        delta=torch.zeros_like(z0,requires_grad=(method!='none'));opt=torch.optim.Adam([delta],lr=.01) if delta.requires_grad else None
        record_steps={0,1,2,5,10,20,40,60,80,100}
        for step in range(steps+1):
          z=z0+delta*masks[where];decoded_n=ae.decode(z);decoded=decoded_n*std_t+mean_t
          parts=physical_nll(decoded_n,torch.as_tensor(length,device=device),mean_t,std_t,geom,torch.as_tensor(states,device=device),obs,torch.full((B,),VAR,device=device),C)
          full=sum(parts.values());vonly=parts['velocity']
          if step in record_steps:
            pred_world=recover_from_ric(decoded.detach(),22).cpu().numpy()
            for j,(sid,i,ep) in enumerate(ids):
              cleanref=clean_world[j]; initialref=recover_from_ric(ref0[j:j+1].detach(),22)[0].cpu().numpy()
              mc=motion_metrics(pred_world[j],cleanref,states[j,:,:length[j]],ep,int(length[j]));mi=motion_metrics(pred_world[j],initialref,states[j,:,:length[j]],ep,int(length[j]))
              initial=float(motion_metrics(winit[j],initialref,states[j,:,:length[j]],ep,int(length[j]))['target_stick_support_speed_m_s'])
              row={'panel':label,'source':sid,'row':i,'kind':kind,'sign':sign,'method':name,'step':step,'initial_stick_speed_m_s':initial,'stick_speed_reduction_fraction':(initial-mc['target_stick_support_speed_m_s'])/max(initial,1e-8),'physical_full':float(full.detach()),'physical_velocity':float(vonly.detach()),'latent_delta_norm':float((delta.detach()[j]*masks[where][j]).norm().item()),**{'clean_'+k:v for k,v in mc.items()},**{'initialAE_'+k:v for k,v in mi.items()}}
              traj.append(row)
          if step==steps or method=='none':break
          if method=='prox':loss=.5*(((decoded[:, :, feature]-ref0[:,:,feature])/sigt).square()*proxmask).sum()/B
          elif method=='phys':loss=full
          elif method=='prox_phys':loss=.5*(((decoded[:,:,feature]-ref0[:,:,feature])/sigt).square()*proxmask).sum()/B+full
          elif method=='prox_vel':loss=.5*(((decoded[:,:,feature]-ref0[:,:,feature])/sigt).square()*proxmask).sum()/B+vonly
          elif method=='latent_phys':loss=.5*((delta*masks[where]/latent_std).square()).sum()/B+full
          elif method=='oracle_phys':loss=.5*(((decoded[:,:,feature]-oracle[:,:,feature])/sigt).square()*proxmask).sum()/B+full
          elif method=='oracle_only':loss=.5*(((decoded[:,:,feature]-oracle[:,:,feature])/sigt).square()*proxmask).sum()/B
          opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with open(out/f'{label}_optimization_trajectory.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=traj[0]);w.writeheader();w.writerows(traj)


def world_metrics(w,states,episode,clean=None):
    from models.foot_contact.geometry import foot_measurements
    # one motion [T,22,3], support is the state-selected pad/toe point
    t=len(w);g=torch.as_tensor(get_geometry());x=torch.as_tensor(w,dtype=torch.float32)
    a=x[:,[7,8]].transpose(0,1);toe=x[:,[10,11]].transpose(0,1)
    points,_,_=foot_measurements(a,toe,g)
    support=[]
    for s in (0,1): support.append(points[s,torch.arange(t),torch.where(torch.as_tensor(states[s])>=5,2,1)])
    support=np.stack([v.numpy() for v in support]);vel=np.diff(support,axis=1)*FPS
    rootv=np.diff(w[:,0][:,[0,2]],axis=0)*FPS
    selected=np.zeros((2,t-1),bool);start,side=episode;selected[side,start:start+6]=True
    sv=np.linalg.norm(vel[..., [0,2]],axis=-1)
    m={'stick_speed':float(sv[selected].mean()),'stick_rms':float(np.sqrt(np.mean(sv[selected]**2))), 'root_speed':float(np.linalg.norm(rootv[start:start+6],axis=-1).mean()),'root_path':float(np.linalg.norm(np.diff(w[:,0][:,[0,2]],axis=0),axis=-1).sum())}
    if clean is not None:
      d=w-clean;dv=np.diff(d[:, :, [0,2]],axis=0)*FPS;m['body_vel_rmse']=float(np.sqrt(np.mean(np.sum(dv[start:start+6]**2,axis=-1))))
    return m

def stage3_solve(clean,n,states,episode,kind,sign,sigma):
    """Exact restricted-coordinate quadratic from the Stage 3 specification."""
    start,side=episode;rootN=2*(n-1);N=rootN+4*n
    a=np.zeros(N);direction=None
    # Match corruption coordinates to the actual clean sample.
    corr,direction=make_corruption(clean,n,states,side,episode,kind,sign)
    from utils.motion_process import recover_from_ric
    wc=recover_from_ric(torch.tensor(clean[None],dtype=torch.float32),22)[0].numpy();wx=recover_from_ric(torch.tensor(corr[None],dtype=torch.float32),22)[0].numpy()
    # Extract world root increments and both foot translations relative to clean.
    dr=np.diff(wx[:,0][:,[0,2]]-wc[:,0][:,[0,2]],axis=0);a[:rootN]=dr.reshape(-1)
    root_shift=wx[:,0][:,[0,2]]-wc[:,0][:,[0,2]]
    for f,j in enumerate(((7,10),(8,11))):
      trans=(wx[:,j[0]][:,[0,2]]-wc[:,j[0]][:,[0,2]])-root_shift
      a[rootN+f*2*n:rootN+(f+1)*2*n]=trans.reshape(-1)
    # Rows encode support displacement x/z for the six original STICK transitions.
    rr=[];cc=[];vv=[];b=[]
    from models.foot_contact.geometry import foot_measurements
    geom=torch.as_tensor(get_geometry());ank=torch.tensor(wc[:,[7,8][side]],dtype=torch.float32)[None];toe=torch.tensor(wc[:,[10,11][side]],dtype=torch.float32)[None]
    pts,_,_=foot_measurements(ank,toe,geom[side:side+1])
    for k in range(6):
      edge=start+k;idx=2 if states[side,edge+1]>=5 else 1
      bs=(pts[0,edge+1,idx,[0,2]]-pts[0,edge,idx,[0,2]]).numpy();b.extend(bs.tolist())
      for d in range(2):
        row=2*k+d;rr.extend([row,row,row]);cc.extend([2*edge+d,rootN+side*2*n+2*edge+d,rootN+side*2*n+2*(edge+1)+d]);vv.extend([1.,-1.,1.])
    J=csr_matrix((vv,(rr,cc)),shape=(12,N));R=np.full(N,1/sigma**2);R[rootN:]*=2
    p=FPS**2*C/(VAR*SCALES['stick_speed_sd']**2)
    H=csr_matrix((R,(np.arange(N),np.arange(N))),shape=(N,N))+p*(J.T@J)
    rhs=R*a-p*(J.T@np.asarray(b));z=spsolve(H.tocsc(),rhs)
    # Apply optimum in world coordinates: root increments translate every joint; foot translations move ankle/toe equally.
    out=wc.copy();rootdelta=z[:rootN].reshape(-1,2);out[:, :, [0,2]]+=np.concatenate([np.zeros((1,2)),np.cumsum(rootdelta,axis=0)],axis=0)[:,None,:]
    for f,j in enumerate(((7,10),(8,11))):
      off=z[rootN+f*2*n:rootN+(f+1)*2*n].reshape(n,2)
      out[:,j,0]+=off[:,0,None];out[:,j,2]+=off[:,1,None]
    return out,wc,wx

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['verify','stage3','ae','optimize'],default='verify');p.add_argument('--input-dir',default='/disk2/janine/physmard_ae_recovery/input');p.add_argument('--out',default='/disk2/janine/physmard_ae_recovery');p.add_argument('--device',default='cuda:0');p.add_argument('--ae',default='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar');p.add_argument('--mean',default='/disk2/janine/physmard_ae_recovery/input/Mean.npy');p.add_argument('--std',default='/disk2/janine/physmard_ae_recovery/input/Std.npy');p.add_argument('--panel',choices=['archived','diagnostic','both'],default='both');a=p.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
 with np.load(pathlib.Path(a.input_dir)/'recorded_panel_64.npz',allow_pickle=False) as z: ric=z['ric'];lens=z['lengths'];ids=z['motion_ids']
 with np.load(pathlib.Path(a.input_dir)/'obs_recorded.npz',allow_pickle=False) as z: obs={k:z[k] for k in z.files}
 assert np.array_equal(ids,obs['motion_ids']) and np.array_equal(lens,obs['lengths'])
 # Save exact selection using archived states first; diagnostic Viterbi panel follows in AE stage.
 sel=select_archived(ids,lens,obs['states_ind']);print('archived eligible unique sources',len(sel))
 if a.stage=='verify':return
 from utils.motion_process import recover_from_ric
 rows=[]
 if a.stage=='stage3':
  rows=[]
  for sid,(i,ep) in sel.items():
   n=int(lens[i]);st=obs['states_ind'][i,:,:n];clean=ric[i,:n]
   for kind in ('clean','foot_drift','root_drift','foot_jitter','root_jitter'):
    for sign in ((0,) if kind=='clean' else (-1,1)):
     corr=clean.copy() if kind=='clean' else make_corruption(clean,n,st,ep[1],ep,kind,sign)[0]
     wc=recover_from_ric(torch.tensor(clean[None],dtype=torch.float32),22)[0].numpy();wx=recover_from_ric(torch.tensor(corr[None],dtype=torch.float32),22)[0].numpy()
     for sigma in (.002,.01,.05):
      opt,_,_=stage3_solve(clean,n,st,ep,'clean' if kind=='clean' else kind,1 if kind=='clean' else sign,sigma)
      before=world_metrics(wx,st,ep,wc);after=world_metrics(opt,st,ep,wc)
      rows.append({'panel':'archived','source':sid,'kind':kind,'sign':sign,'sigma_m':sigma,'stick_before_m_s':before['stick_speed'],'stick_after_m_s':after['stick_speed'],'body_vel_rmse_before_m_s':before['body_vel_rmse'],'body_vel_rmse_after_m_s':after['body_vel_rmse'],'root_path_before_m':before['root_path'],'root_path_after_m':after['root_path']})
  with open(out/'stage3_motion_space.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
  print('wrote Stage 3 rows',len(rows));return
 if a.stage=='ae':
  geom=get_geometry();device=torch.device(a.device)
  diag=viterbi_plans(ric,lens,geom,None,None,device)
  dsel=select_archived(ids,lens,diag)
  print('eligible archived / diagnostic',len(sel),len(dsel))
  assert len(sel)==31 and len(dsel)==18
  mean=np.load(a.mean).astype(np.float32);std=np.load(a.std).astype(np.float32)
  panels=[('archived',sel,obs['states_ind']),('diagnostic',dsel,diag)]
  validate_matched_injections(panels,ric,lens,out)
  run_ae_panel([(sel,obs['states_ind']),(dsel,diag)],ric,lens,ids,None,mean,std,device,a.ae,out)
  return
 if a.stage=='optimize':
  diag=viterbi_plans(ric,lens,get_geometry(),None,None,torch.device(a.device));dsel=select_archived(ids,lens,diag)
  mean=np.load(a.mean).astype(np.float32);std=np.load(a.std).astype(np.float32)
  if a.panel in ('archived','both'):optimize_panel('archived',sel,obs['states_ind'],ric,lens,mean,std,a.ae,torch.device(a.device),out)
  if a.panel in ('diagnostic','both'):optimize_panel('diagnostic',dsel,diag,ric,lens,mean,std,a.ae,torch.device(a.device),out)
  return
 for sid,(i,ep) in sel.items():
  n=int(lens[i]);states=obs['states_ind'][i,:,:n]; clean=ric[i,:n]
  for kind in ('foot_drift','root_drift','foot_jitter','root_jitter'):
   for sign in (-1,1):
    corr,u=make_corruption(clean,n,states,0,ep,kind,sign)
    wc=recover_from_ric(torch.tensor(corr[None],dtype=torch.float32),22)[0].numpy();w0=recover_from_ric(torch.tensor(clean[None],dtype=torch.float32),22)[0].numpy()
    rows.append({'source':sid,'row':i,'length':n,'side':ep[1],'start':ep[0],'kind':kind,'sign':sign,'clean_root_path':float(np.linalg.norm(np.diff(w0[:,0][:,[0,2]],axis=0),axis=-1).sum()),'corrupt_root_path':float(np.linalg.norm(np.diff(wc[:,0][:,[0,2]],axis=0),axis=-1).sum()),'direction_x':u[0],'direction_z':u[1]})
 with open(out/'stage3_cases.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('saved',len(rows),'signed cases')
if __name__=='__main__':main()
