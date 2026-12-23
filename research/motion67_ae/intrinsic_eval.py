"""Score the trained intrinsic AE's actual constrained world-space output."""
import csv, json
from pathlib import Path
import numpy as np
import torch
from models.AE import AE_models
import candidate, chain, fixed_lengths, panel

ROOT=Path(__file__).resolve().parents[2]
DATA=Path('/tmp/physmard-gradient-audit/data/HumanML3D')
HIST=Path('/home/sogang/jaehoon/MARDM/cawd_bottleneck_workspace/research/bwdr_phase_separated_ae/results/E_native_step10000_predictions.npz')
EXTRA=Path('/home/sogang/jaehoon/MARDM/cawd_bottleneck_workspace/research/cawd_contact_posterior_audit/results/recorded_panel_64.npz')
STEPS=(1000,2000,5000,10000)
BONE_NAMES=('LHip','RHip','Spine1','LKnee','RKnee','Spine2','LAnkle','RAnkle','Spine3','LFoot','RFoot','Neck','LCollar','RCollar','Head','LShoulder','RShoulder','LElbow','RElbow','LWrist','RWrist')

def rmse(x): return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))
def hf(x):
    x=np.asarray(x,dtype=np.float64)
    return x[2:-2]-np.stack([x[i:i+5].mean(0) for i in range(len(x)-4)]) if len(x)>=5 else np.zeros((0,)+x.shape[1:])
def arrays():
    a=np.load(HIST);b=np.load(EXTRA); ids=set(panel.EXTRA_IDS)
    keep=np.array([str(mid) in ids for mid in b['motion_ids']])
    return [('primary',a['motion_ids'],a['reference'],a['lengths']),('secondary',b['motion_ids'][keep],b['ric'][keep],b['lengths'][keep])]

def transform(raw,mu,sd,device):
    return torch.as_tensor((candidate.encode(raw)-panel.levels(mu,len(raw)))/panel.levels(sd,len(raw)),device=device,dtype=torch.float32)[None]

def reach_stats(y):
    c=candidate.CONFIG;parts=chain.unpack(y,c);root,point,v,u,_=parts
    L=root.new_tensor([0.,*fixed_lengths.LENGTHS]);a,foot,R=chain.endpoints(point,v,L,c)
    preferred=chain.preferred(root,u,L,c,len(root));pelvis=chain.pelvis(preferred,a,R,c,len(root))
    delta=torch.linalg.vector_norm(pelvis-preferred,dim=-1)
    preferred_delta=torch.linalg.vector_norm(preferred-root,dim=-1)
    span=torch.linalg.vector_norm(a[:,1]-a[:,0],dim=-1)
    cap=R.sum()
    return float((delta>1e-6).sum()),float(delta.max()),float((span>cap+1e-8).sum()),float((span-cap).clamp_min(0).max()),float((preferred_delta>1e-6).sum()),float(preferred_delta.max())

def metrics(pred,ref,y,mid,panel_name,step):
    sc=panel.score(pred,ref); pv=np.diff(pred[:,0],axis=0)*20; gv=np.diff(ref[:,0],axis=0)*20
    ph=np.linalg.norm(pv[:,[0,2]],axis=-1);gh=np.linalg.norm(gv[:,[0,2]],axis=-1);err=pv-gv
    fast=gh>.05; ang=np.arctan2(gv[:,0]*pv[:,2]-gv[:,2]*pv[:,0],(gv[:,[0,2]]*pv[:,[0,2]]).sum(-1))
    rp=pred[-1,0,[0,2]]-pred[0,0,[0,2]];rg=ref[-1,0,[0,2]]-ref[0,0,[0,2]]
    sp=panel.support(pred);sg=panel.support(ref);plants=panel.plant(sg,10);edges=np.zeros((len(ref)-1,2),bool);disp=[];plantv=[];plantj=[]
    for st,foot in zip(*np.where(plants)):
        edges[st:st+10,foot]=True; q=sp[st:st+11,foot]; disp.append(np.linalg.norm((q[-1]-q[0])[[0,2]])*100)
        plantv.extend(np.linalg.norm(np.diff(q[:,[0,2]],axis=0),axis=-1)*20*100)
        plantj.append(np.sqrt(np.mean(np.sum(panel.jitter(q[None])[0]**2,axis=-1)))*1000)
    _,_,_,_,swing=panel.refdata(ref,10);air=(sg[:-1,:,1]>.08)&(sg[1:,:,1]>.08)&~edges
    bpred=panel.bones(pred);bref=panel.bones(ref);bd=bpred-bref
    fixed=np.abs(bpred-np.asarray(fixed_lengths.LENGTHS)[None])*1000
    high=hf(err[:,[0,2]]);high_gt=hf(gv[:,[0,2]]);high_pred=hf(pv[:,[0,2]])
    # Root and body movement quantities are evaluated in the same world coordinates.
    out=dict(panel=panel_name,step=step,motion_id=str(mid),frames=len(ref),**sc)
    hjp=panel.jitter(pred[:,[1,2]].transpose(1,0,2)) if len(pred)>=5 else np.zeros((2,0,3));hjg=panel.jitter(ref[:,[1,2]].transpose(1,0,2)) if len(ref)>=5 else np.zeros((2,0,3));hje=panel.jitter((pred-ref)[:,[1,2]].transpose(1,0,2)) if len(ref)>=5 else np.zeros((2,0,3))
    out.update(rootvel_x_cm_s=rmse(err[:,0])*100,rootvel_y_cm_s=rmse(err[:,1])*100,rootvel_z_cm_s=rmse(err[:,2])*100,root_velocity_rmse_horizontal_cm_s=rmse(err[:,[0,2]])*100,root_velocity_rmse_vertical_cm_s=rmse(err[:,1])*100,root_velocity_rmse_3d_cm_s=rmse(err)*100,
        gt_root_speed_m_s=float(gh.mean()),pred_root_speed_m_s=float(ph.mean()),root_speed_bias_cm_s=float((ph-gh).mean()*100),root_speed_ratio=float(ph.mean()/max(gh.mean(),1e-12)),
        direction_error_deg=float(np.degrees(np.abs(ang[fast])).mean()) if fast.any() else np.nan,
        root_displacement_error_cm=float(np.linalg.norm(rp-rg)*100),root_travel_m=float(ph.sum()/20),gt_root_travel_m=float(gh.sum()/20),
        root_velocity_jitter_error_cm_s=rmse(high)*100,planted_windows=int(plants.sum()),planted_speed_pred_cm_s=float(np.mean(plantv)) if plantv else np.nan,
        gt_root_velocity_jitter_cm_s=float(np.sqrt(np.mean(np.sum(high_gt**2,axis=-1)))*100) if high_gt.size else np.nan,pred_root_velocity_jitter_cm_s=float(np.sqrt(np.mean(np.sum(high_pred**2,axis=-1)))*100) if high_pred.size else np.nan,
        planted_speed_rms_cm_s=float(np.sqrt(np.mean(np.square(plantv)))) if plantv else np.nan,planted_disp_cm=float(np.mean(disp)) if disp else np.nan,
        planted_jitter_mm=float(np.mean(plantj)) if plantj else np.nan,
        swing_foot_speed_m_s=float(np.linalg.norm(np.diff(sp,axis=0)[swing],axis=-1).mean()*20) if swing.any() else np.nan,
        airborne_foot_speed_m_s=float(np.linalg.norm(np.diff(sp,axis=0)[air],axis=-1).mean()*20) if air.any() else np.nan,
        airborne_lift_cm=float(np.maximum(sp[:-1,:,1],sp[1:,:,1])[air].mean()*100) if air.any() else np.nan,
        ground_penetration_mean_mm=float(np.maximum(-sp[...,1],0).mean()*1000),ground_penetration_peak_mm=float(np.maximum(-sp[...,1],0).max()*1000),
        hip_jitter_pred_mm=float(np.sqrt(np.mean(np.sum(hjp*hjp,axis=-1)))*1000) if hjp.size else np.nan,hip_jitter_gt_mm=float(np.sqrt(np.mean(np.sum(hjg*hjg,axis=-1)))*1000) if hjg.size else np.nan,hip_jitter_error_mm=float(np.sqrt(np.mean(np.sum(hje*hje,axis=-1)))*1000) if hje.size else np.nan,
        fixed_length_max_abs_mm=float(fixed.max()),fixed_length_rmse_mm=rmse(fixed),bone_bias_mean_mm=float(bd.mean()*1000),
        bone_rmse_recording_mm=rmse(bd)*1000,hip_velocity_error_cm_s=rmse(np.diff(pred[:,[1,2]],axis=0)-np.diff(ref[:,[1,2]],axis=0))*2000,
        knee_velocity_error_cm_s=rmse(np.diff(pred[:,[4,5]],axis=0)-np.diff(ref[:,[4,5]],axis=0))*2000,
        whole_body_speed_m_s=float(np.linalg.norm(np.diff(pred,axis=0),axis=-1).mean()*20),upper_body_speed_m_s=float(np.linalg.norm(np.diff(pred[:,12:],axis=0),axis=-1).mean()*20),
        world_rmse_cm=rmse(pred-ref)*100,root_relative_rmse_cm=rmse((pred[:,1:]-pred[:,0:1])-(ref[:,1:]-ref[:,0:1]))*100)
    nr,nmax,na,amax,npref,prefmax=reach_stats(torch.as_tensor(y,dtype=torch.float64));out.update(reach_corrected_frames=nr,reach_max_pelvis_shift_mm=nmax*1000,ankle_span_constrained_frames=na,ankle_span_excess_mm=amax*1000,preferred_pelvis_shift_frames=npref,preferred_pelvis_shift_max_mm=prefmax*1000)
    return out

def main():
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');outdir=ROOT/'research/motion67_ae/results/intrinsic';outdir.mkdir(exist_ok=True)
    stat=np.load(outdir/'normalizer.npz');mu,sd=stat['mean'],stat['std'];model=AE_models['AE_Model'](input_width=67).to(device).eval(); rows=[];bone_rows=[]
    for step in STEPS:
      ck=torch.load(outdir/f'ae_step{step:05d}.pt',map_location=device,weights_only=False);model.load_state_dict(ck['model'])
      for pn,ids,refs,lens in arrays():
       for mid,raw0,ll in zip(ids,refs,lens):
        n=(min(int(ll),196)//4)*4
        if n<64:continue
        raw=raw0[:n].astype(np.float64);ref=panel.ric(raw)
        with torch.no_grad():z=model(transform(raw,mu,sd,device));den=z[0].double()*torch.as_tensor(panel.levels(sd,n),device=device,dtype=torch.float64)+torch.as_tensor(panel.levels(mu,n),device=device,dtype=torch.float64);pred=candidate.world(den).cpu().numpy()
        rows.append(metrics(pred,ref,den.detach().cpu().numpy(),mid,pn,step))
        bp=panel.bones(pred);bg=panel.bones(ref);template=np.asarray(fixed_lengths.LENGTHS)
        for j,name in enumerate(BONE_NAMES):
          ed=bp[:,j]-template[j];eg=bp[:,j]-bg[:,j]
          bone_rows.append(dict(panel=pn,step=step,motion_id=str(mid),bone=name,template_length_mm=float(template[j]*1000),predicted_mean_length_mm=float(bp[:,j].mean()*1000),template_signed_bias_mm=float(ed.mean()*1000),template_rmse_mm=float(np.sqrt(np.mean(ed**2))*1000),template_max_abs_error_mm=float(np.max(np.abs(ed))*1000),recording_signed_bias_mm=float(eg.mean()*1000),recording_rmse_mm=float(np.sqrt(np.mean(eg**2))*1000),recording_temporal_sd_change_mm=float(bp[:,j].std()*1000-bg[:,j].std()*1000)))
      print('intrinsic evaluated',step,len(rows),flush=True)
    with (outdir/'per_motion.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (outdir/'per_bone.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(bone_rows[0]));w.writeheader();w.writerows(bone_rows)
    keys=[k for k in rows[0] if k not in ('panel','step','motion_id','frames')];summary=[]
    for pn in ('primary','secondary'):
      for step in STEPS:
       q=[r for r in rows if r['panel']==pn and r['step']==step];s=dict(panel=pn,step=step,n=len(q));s.update({k:float(np.nanmean([r[k] for r in q])) for k in keys});summary.append(s)
    with (outdir/'absolute_summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    (outdir/'config.json').write_text(json.dumps(dict(device=str(device),primary=128,secondary=45,steps=STEPS,decoder='candidate.CONFIG; constrained world output; no postprojection',fixed_template='candidate fixed_lengths.LENGTHS',bootstrap='see paired_summary.csv; source families pair mirrored IDs'),indent=2)+'\n')
    print('wrote',len(rows),'intrinsic records')
if __name__=='__main__':main()
