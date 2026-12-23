"""Detailed offline root, skeletal and foot analyses for saved AE checkpoints."""
import csv, json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.AE import AE_models
from utils.cawd import ric_to_cawd, cawd_to_world_joints
from utils.motion_process import recover_from_ric
import motion67, panel

ROOT=Path(__file__).resolve().parents[2]
DATA=Path('/tmp/physmard-gradient-audit/data/HumanML3D')
HIST=Path('/home/sogang/jaehoon/MARDM/cawd_bottleneck_workspace/research/bwdr_phase_separated_ae/results/E_native_step10000_predictions.npz')
EXTRA=Path('/home/sogang/jaehoon/MARDM/cawd_bottleneck_workspace/research/cawd_contact_posterior_audit/results/recorded_panel_64.npz')
OUT=ROOT/'research/motion67_ae/results'
ARMS=('native','cawd','motion67'); STEPS=(1000,2000,5000,10000); XZ=[0,2]
BONE_NAMES=['LHip','RHip','Spine1','LKnee','RKnee','Spine2','LAnkle','RAnkle','Spine3','LFoot','RFoot','Neck','LCollar','RCollar','Head','LShoulder','RShoulder','LElbow','RElbow','LWrist','RWrist']

def dct_motion_type(mid):
 p=DATA/'texts'/f'{mid}.txt'
 if not p.exists(): return 'unlabeled'
 text=p.read_text(errors='ignore').splitlines(); cap=(text[0].split('#')[0].lower() if text else '')
 groups=[('run',['run','jog','sprint']),('walk',['walk','stroll','march']),('dance',['dance','dancing']),('jump',['jump','hop','leap']),('turn',['turn','circle','spin']),('stairs',['stairs','stair','climb']),('sit_stand',['sit','stand','kneel','crouch']),('kick',['kick','punch','throw','wave'])]
 for label,words in groups:
  if any(w in cap for w in words): return label
 return 'other'
def speed_bin(v):
 if v<.1:return '<0.1'
 if v<.3:return '0.1-0.3'
 if v<.6:return '0.3-0.6'
 return '>=0.6'
def batches():
 a=np.load(HIST);b=np.load(EXTRA); keep=np.array([str(x) in panel.EXTRA_IDS for x in b['motion_ids']])
 return [('primary',a['motion_ids'],a['reference'],a['lengths']),('secondary',b['motion_ids'][keep],b['ric'][keep],b['lengths'][keep])]
def prepare(raw,arm,mu,sd,device):
 x=torch.as_tensor(raw[None],device=device,dtype=torch.float32); n=len(raw)
 if arm=='native': return (x-torch.as_tensor(mu[0],device=device,dtype=x.dtype))/torch.as_tensor(sd[0],device=device,dtype=x.dtype)
 if arm=='cawd':
  y=ric_to_cawd(x);m=torch.as_tensor(np.broadcast_to(mu[0],(1,n,67)).copy(),device=device,dtype=x.dtype);s=torch.as_tensor(np.broadcast_to(sd[0],(1,n,67)).copy(),device=device,dtype=x.dtype);m[:,-1]=torch.as_tensor(mu[1],device=device,dtype=x.dtype);s[:,-1]=torch.as_tensor(sd[1],device=device,dtype=x.dtype);return (y-m)/s
 lev=panel.levels(mu,n);scale=panel.levels(sd,n);return torch.as_tensor((motion67.encode(raw)-lev)/scale,device=device,dtype=x.dtype)[None]
def decode_pred(z,arm,mu,sd):
 if arm=='native': return recover_from_ric(z*torch.as_tensor(sd[0],device=z.device,dtype=z.dtype)+torch.as_tensor(mu[0],device=z.device,dtype=z.dtype),22)[0].cpu().numpy()
 if arm=='cawd':
  n=z.shape[1];m=torch.as_tensor(np.broadcast_to(mu[0],(1,n,67)).copy(),device=z.device,dtype=z.dtype);s=torch.as_tensor(np.broadcast_to(sd[0],(1,n,67)).copy(),device=z.device,dtype=z.dtype);m[:,-1]=torch.as_tensor(mu[1],device=z.device,dtype=z.dtype);s[:,-1]=torch.as_tensor(sd[1],device=z.device,dtype=z.dtype);return cawd_to_world_joints(z*s+m)[0].cpu().numpy()
 n=z.shape[1];return motion67.decode(z[0].cpu().numpy()*panel.levels(sd,n)+panel.levels(mu,n),world=True)
def high_frequency(v):
 if len(v)<5:return np.zeros((0,)+v.shape[1:])
 return v[2:-2]-np.stack([v[i:i+5].mean(0) for i in range(len(v)-4)])
def jitter_rms(v):
 hi=high_frequency(v)
 return float(np.sqrt(np.mean(np.sum(hi*hi,axis=-1)))) if len(hi) else np.nan
def foot_metrics(pred,ref):
 gp=panel.support(ref);pp=panel.support(pred); planted=panel.plant(gp,10); contact_edge=np.zeros((len(ref)-1,2),bool); intervals=[]
 for start,foot in zip(*np.where(planted)):
  contact_edge[start:start+10,foot]=True; intervals.append((int(start),int(foot)))
 gt_v=np.diff(gp,axis=0)*20; pr_v=np.diff(pp,axis=0)*20
 cv_gt=[];cv_pred=[];disp_gt=[];disp_pred=[];jit_gt=[];jit_pred=[]
 for start,foot in intervals:
  g=gp[start:start+11,foot];q=pp[start:start+11,foot]
  cv_gt.extend(np.linalg.norm(np.diff(g,axis=0)[:,XZ],axis=-1)*20);cv_pred.extend(np.linalg.norm(np.diff(q,axis=0)[:,XZ],axis=-1)*20)
  disp_gt.append(np.linalg.norm((g[-1]-g[0])[XZ])*100);disp_pred.append(np.linalg.norm((q[-1]-q[0])[XZ])*100)
  jit_gt.append(jitter_rms(g));jit_pred.append(jitter_rms(q))
 _,_,_,_,swing=panel.refdata(ref,10)
 air=(gp[:-1,:,1]>.08)&(gp[1:,:,1]>.08)&~contact_edge
 penetration=np.maximum(-pp[...,1],0)
 return dict(contact_windows=len(intervals),planted_speed_gt_cm_s=float(np.mean(cv_gt)) if cv_gt else np.nan,
  planted_speed_pred_cm_s=float(np.mean(cv_pred)) if cv_pred else np.nan,planted_speed_pred_rms_cm_s=float(np.sqrt(np.mean(np.square(cv_pred)))) if cv_pred else np.nan,
  planted_displacement_gt_cm=float(np.mean(disp_gt)) if disp_gt else np.nan,planted_displacement_pred_cm=float(np.mean(disp_pred)) if disp_pred else np.nan,
  planted_jitter_gt_mm=float(np.nanmean(jit_gt)*1000) if jit_gt else np.nan,planted_jitter_pred_mm=float(np.nanmean(jit_pred)*1000) if jit_pred else np.nan,
  swing_edges=int(swing.sum()),swing_speed_gt_m_s=float(np.linalg.norm(gt_v[swing],axis=-1).mean()) if swing.any() else np.nan,swing_speed_pred_m_s=float(np.linalg.norm(pr_v[swing],axis=-1).mean()) if swing.any() else np.nan,swing_horizontal_speed_gt_m_s=float(np.linalg.norm(gt_v[swing][:,XZ],axis=-1).mean()) if swing.any() else np.nan,swing_horizontal_speed_pred_m_s=float(np.linalg.norm(pr_v[swing][:,XZ],axis=-1).mean()) if swing.any() else np.nan,
  airborne_edges=int(air.sum()),air_speed_gt_m_s=float(np.linalg.norm(gt_v[air],axis=-1).mean()) if air.any() else np.nan,
  air_speed_pred_m_s=float(np.linalg.norm(pr_v[air],axis=-1).mean()) if air.any() else np.nan,
  air_horizontal_speed_gt_m_s=float(np.linalg.norm(gt_v[air][:,XZ],axis=-1).mean()) if air.any() else np.nan,
  air_horizontal_speed_pred_m_s=float(np.linalg.norm(pr_v[air][:,XZ],axis=-1).mean()) if air.any() else np.nan,
  air_lift_gt_cm=float(np.mean(np.maximum(gp[:-1,:,1],gp[1:,:,1])[air])*100) if air.any() else np.nan,air_lift_pred_cm=float(np.mean(np.maximum(pp[:-1,:,1],pp[1:,:,1])[air])*100) if air.any() else np.nan,
  air_peak_lift_gt_cm=float(np.max(gp[...,1])*100),air_peak_lift_pred_cm=float(np.max(pp[...,1])*100),
  penetration_mean_mm=float(penetration.mean()*1000),penetration_peak_mm=float(penetration.max()*1000),penetrating_frame_foot_fraction=float((pp[...,1]<0).mean()))
def root_metrics(pred,ref):
 gv=np.diff(ref[:,0],axis=0)*20;pv=np.diff(pred[:,0],axis=0)*20;gh=np.linalg.norm(gv[:,XZ],axis=-1);ph=np.linalg.norm(pv[:,XZ],axis=-1)
 err=pv-gv;mask=gh>.05
 # 5-edge moving-average residual is the high-frequency velocity component.
 gj=jitter_rms(gv[:,XZ]);pj=jitter_rms(pv[:,XZ]);
 angle=np.arctan2(gv[:,0]*pv[:,2]-gv[:,2]*pv[:,0],(gv[:,XZ]*pv[:,XZ]).sum(-1))
 initial=pred[0,0,XZ]-ref[0,0,XZ];final=pred[-1,0,XZ]-ref[-1,0,XZ];dgt=ref[-1,0,XZ]-ref[0,0,XZ];dpr=pred[-1,0,XZ]-pred[0,0,XZ]
 return dict(root_velocity_rmse_3d_cm_s=float(np.sqrt(np.mean(err**2))*100),root_velocity_rmse_horizontal_cm_s=float(np.sqrt(np.mean(err[:,XZ]**2))*100),root_velocity_rmse_vertical_cm_s=float(np.sqrt(np.mean(err[:,1]**2))*100),
  gt_root_speed_m_s=float(gh.mean()),pred_root_speed_m_s=float(ph.mean()),signed_root_speed_bias_cm_s=float((ph-gh).mean()*100),root_speed_ratio=float(ph.mean()/max(gh.mean(),1e-9)),
  directional_error_deg=float(np.degrees(np.abs(angle[mask])).mean()) if mask.any() else np.nan,direction_sample_count=int(mask.sum()),
  gt_root_velocity_jitter_cm_s=float(gj*100),pred_root_velocity_jitter_cm_s=float(pj*100),root_velocity_jitter_error_cm_s=float(np.sqrt(np.mean(high_frequency(pv[:,XZ]-gv[:,XZ])**2))*100),
  root_endpoint_position_error_cm=float(np.linalg.norm(final)*100),root_displacement_error_cm=float(np.linalg.norm(dpr-dgt)*100),root_path_length_gt_m=float(np.linalg.norm(gv[:,XZ],axis=-1).sum()/20),root_path_length_pred_m=float(np.linalg.norm(pv[:,XZ],axis=-1).sum()/20),root_path_length_bias_m=float((np.linalg.norm(pv[:,XZ],axis=-1).sum()-np.linalg.norm(gv[:,XZ],axis=-1).sum())/20),
  gt_mean_root_vertical_speed_m_s=float(np.mean(np.abs(gv[:,1]))),pred_mean_root_vertical_speed_m_s=float(np.mean(np.abs(pv[:,1]))))
def bone_rows(pred,ref,panel_name,arm,step,mid):
 gt=panel.bones(ref);pr=panel.bones(pred);out=[]
 for j,name in enumerate(BONE_NAMES):
  d=pr[:,j]-gt[:,j]
  out.append(dict(panel=panel_name,arm=arm,step=step,motion_id=mid,bone=name,gt_mean_length_mm=float(gt[:,j].mean()*1000),pred_mean_length_mm=float(pr[:,j].mean()*1000),signed_length_bias_mm=float(d.mean()*1000),length_rmse_mm=float(np.sqrt(np.mean(d*d))*1000),gt_temporal_sd_mm=float(gt[:,j].std()*1000),pred_temporal_sd_mm=float(pr[:,j].std()*1000),temporal_sd_change_mm=float((pr[:,j].std()-gt[:,j].std())*1000),residual_temporal_sd_mm=float(d.std()*1000)))
 return out
def write_csv(path,rows):
 if not rows:return
 keys=list(rows[0]);
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def main():
 device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'); all_rows=[];bones=[]
 for arm in ARMS:
  d=OUT/arm;ns=np.load(d/'normalizer.npz');mu=ns['mean'];sd=ns['std']
  model=AE_models['AE_Model'](input_width=67).to(device).eval()
  for step in STEPS:
   ck=torch.load(d/f'ae_step{step:05d}.pt',map_location=device,weights_only=False);model.load_state_dict(ck['model'])
   for panel_name,ids,raws,lens in batches():
    for mid0,raw0,l in zip(ids,raws,lens):
     mid=str(mid0);n=(min(int(l),196)//4)*4
     if n<64:continue
     raw=raw0[:n].astype(np.float64);ref=panel.ric(raw)
     with torch.no_grad():pred=decode_pred(model(prepare(raw,arm,mu,sd,device)),arm,mu,sd)
     sc=panel.score(pred,ref);rm=root_metrics(pred,ref);fm=foot_metrics(pred,ref)
     gt_speed=rm['gt_root_speed_m_s'];v3=np.diff(ref[:,0],axis=0)*20; p3=np.diff(pred[:,0],axis=0)*20
     bone=panel.bones(ref);predbone=panel.bones(pred);jerr=pred-ref;rel=(pred[:,1:]-pred[:,0:1])-(ref[:,1:]-ref[:,0:1])
     feet=[7,8,10,11];rest=[j for j in range(1,22) if j not in feet]
     cap_type=dct_motion_type(mid)
     row=dict(panel=panel_name,arm=arm,step=step,motion_id=mid,frames=n,motion_type=cap_type,gt_speed_bin_m_s=speed_bin(gt_speed),
      world_joint_rmse_cm=float(np.sqrt(np.mean(jerr*jerr))*100),root_relative_joint_rmse_cm=float(np.sqrt(np.mean(rel*rel))*100),
      foot_joint_position_rmse_cm=float(np.sqrt(np.mean(jerr[:,feet]**2))*100),nonfoot_joint_position_rmse_cm=float(np.sqrt(np.mean(jerr[:,rest]**2))*100),
      root_relative_foot_position_rmse_cm=float(np.sqrt(np.mean(rel[:,[j-1 for j in feet]]**2))*100),root_relative_nonfoot_position_rmse_cm=float(np.sqrt(np.mean(rel[:,[j-1 for j in rest]]**2))*100),
      gt_total_root_speed_m_s=float(np.mean(np.linalg.norm(v3,axis=-1))),pred_total_root_speed_m_s=float(np.mean(np.linalg.norm(p3,axis=-1))),
      drift_cm=sc.get('drift',np.nan),drift_error_cm=sc.get('drift_err',np.nan),jitter_mm=sc.get('jitter',np.nan),jitter_error_mm=sc.get('jitter_err',np.nan),bone_rmse_cm=sc['bone'],
      foot_velocity_rmse_cm_s=sc['footvel'],upper_body_speed_m_s=float(np.linalg.norm(np.diff(pred[:,12:],axis=0),axis=-1).mean()*20),total_joint_speed_m_s=float(np.linalg.norm(np.diff(pred,axis=0),axis=-1).mean()*20),
      **rm,**fm)
     all_rows.append(row);bones.extend(bone_rows(pred,ref,panel_name,arm,step,mid))
   print('evaluated',arm,step,flush=True)
 outrows=OUT/'offline';outrows.mkdir(exist_ok=True)
 write_csv(outrows/'per_motion.csv',all_rows);write_csv(outrows/'per_bone_motion.csv',bones)
 metrics=[k for k in all_rows[0] if k not in ('panel','arm','step','motion_id','frames','motion_type','gt_speed_bin_m_s')]
 summary=[];strat=[]
 for key in sorted({(r['panel'],r['arm'],r['step']) for r in all_rows}):
  sub=[r for r in all_rows if (r['panel'],r['arm'],r['step'])==key];z=dict(panel=key[0],arm=key[1],step=key[2],n=len(sub));z.update({m:float(np.nanmean([r[m] for r in sub])) for m in metrics});z['aggregate_root_speed_ratio']=z['pred_root_speed_m_s']/max(z['gt_root_speed_m_s'],1e-9);summary.append(z)
  for field in ['gt_speed_bin_m_s','motion_type']:
   for val in sorted({r[field] for r in sub}):
    g=[r for r in sub if r[field]==val];q=dict(panel=key[0],arm=key[1],step=key[2],stratifier=field,stratum=val,n=len(g));q.update({m:float(np.nanmean([r[m] for r in g])) for m in metrics});strat.append(q)
 write_csv(outrows/'absolute_summary.csv',summary);write_csv(outrows/'stratified_summary.csv',strat)
 # Paired bootstrap by source ID, with identical samples across arms.
 rng=np.random.default_rng(3407);paired=[]
 for panel_name in sorted({r['panel'] for r in all_rows}):
  for step in STEPS:
   by={(r['arm'],r['motion_id']):r for r in all_rows if r['panel']==panel_name and r['step']==step}
   for metric in metrics:
    for control in ('native','cawd'):
     ids=sorted({i for a,i in by if a=='motion67'}&{i for a,i in by if a==control});vals=np.array([by[('motion67',i)][metric]-by[(control,i)][metric] for i in ids],float);ok=np.isfinite(vals);vals=vals[ok];src=np.asarray(ids)[ok]
     if not len(vals):continue
     b=vals[rng.integers(0,len(vals),(10000,len(vals)))].mean(1); paired.append(dict(panel=panel_name,step=step,contrast='motion67-'+control,metric=metric,n=len(vals),mean_difference=float(vals.mean()),ci95_low=float(np.quantile(b,.025)),ci95_high=float(np.quantile(b,.975)),worst_regression=float(vals.max()),worst_motion=str(src[int(vals.argmax())])))
 write_csv(outrows/'paired_differences.csv',paired)
 # Convergence: primary-panel means at each saved checkpoint.
 keys=['root_velocity_rmse_horizontal_cm_s','root_velocity_rmse_vertical_cm_s','signed_root_speed_bias_cm_s','directional_error_deg','root_velocity_jitter_error_cm_s','root_displacement_error_cm','bone_rmse_cm','world_joint_rmse_cm','root_relative_joint_rmse_cm','planted_speed_pred_cm_s','planted_displacement_pred_cm','planted_jitter_pred_mm','air_speed_pred_m_s','air_lift_pred_cm','penetration_mean_mm']
 fig,axs=plt.subplots(3,5,figsize=(19,11));
 for ax,m in zip(axs.flat,keys):
  for arm in ARMS:
   vals=[next((r[m] for r in summary if r['panel']=='primary' and r['arm']==arm and r['step']==s),np.nan) for s in STEPS]
   ax.plot(STEPS,vals,marker='o',label=arm)
  ax.set_title(m.replace('_',' '));ax.set_xlabel('updates');ax.grid(alpha=.25)
 for ax in axs.flat[len(keys):]:ax.axis('off')
 axs[0,0].legend();fig.tight_layout();fig.savefig(outrows/'convergence.png',dpi=160);plt.close(fig)
 (outrows/'config.json').write_text(json.dumps(dict(device=str(device),panels={'primary':128,'secondary':45},steps=STEPS,contact_definition='shared ground-truth panel.plant pad windows (11 frames); airborne support-pad edges: GT pad height > 8 cm at both endpoints and not planted; separate panel.refdata swing mask is also reported',speed_strata=['<0.1','0.1-0.3','0.3-0.6','>=0.6'],bootstrap='10,000 paired source resamples, seed 3407'),indent=2)+'\n')
 print('wrote',len(all_rows),'motion rows',len(bones),'bone rows',len(paired),'paired metrics')
if __name__=='__main__': main()
