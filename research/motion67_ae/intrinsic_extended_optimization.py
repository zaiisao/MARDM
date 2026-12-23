"""Intrinsic frozen-decoder sticking/reconstruction audit at matched budgets."""
import csv,json
from pathlib import Path
import numpy as np,torch
from models.AE import AE_models
import panel,candidate,chain,fixed_lengths
from gradient import supports
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/motion67_ae/results/intrinsic'
HIST=Path('/home/sogang/jaehoon/MARDM/cawd_bottleneck_workspace/research/bwdr_phase_separated_ae/results/E_native_step10000_predictions.npz')
PURE=60;TRADE=40;LR=.03;MOTIONS=('013022','008859','005095','012044')

def norm(x):return np.linalg.norm(x,axis=-1)
def stats(y):
 c=candidate.CONFIG;p=chain.unpack(y,c);root,point,v,u,_=p;L=root.new_tensor([0.,*fixed_lengths.LENGTHS]);a,foot,R=chain.endpoints(point,v,L,c);pre=chain.preferred(root,u,L,c,len(root));actual=chain.pelvis(pre,a,R,c,len(root));d=torch.linalg.vector_norm(actual-pre,dim=-1);span=torch.linalg.vector_norm(a[:,1]-a[:,0],dim=-1)
 pd=torch.linalg.vector_norm(pre-root,dim=-1)
 return dict(reach_corrected_frames=int((d>1e-6).sum()),reach_shift_max_mm=float(d.max()*1000),ankle_span_constrained_frames=int((span>R.sum()+1e-8).sum()),ankle_span_excess_max_mm=float((span-R.sum()).clamp_min(0).max()*1000),preferred_pelvis_shift_frames=int((pd>1e-6).sum()),preferred_pelvis_shift_max_mm=float(pd.max()*1000))
def main():
 dev=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');hist=np.load(HIST);where={str(x):i for i,x in enumerate(hist['motion_ids'])};s=np.load(OUT/'normalizer.npz');mu,sd=s['mean'],s['std'];model=AE_models['AE_Model'](input_width=67).to(dev).eval();model.load_state_dict(torch.load(OUT/'ae_step10000.pt',map_location=dev,weights_only=False)['model']);model.requires_grad_(False);rows=[]
 for mid in MOTIONS:
  i=where[mid];n=int(hist['lengths'][i])//4*4;raw=hist['reference'][i,:n].astype(np.float64);ref=panel.ric(raw);gtpad=panel.support(ref);m=panel.plant(gtpad,10);_,_,_,_,swing=panel.refdata(ref,10);edge=np.zeros((n-1,2),bool)
  for j,q in enumerate(m):
   for f in np.where(q)[0]:edge[j:j+10,f]=True
  height=(gtpad[:-1,:,1]>.08)&(gtpad[1:,:,1]>.08)&~edge
  enc=candidate.encode(raw);levels=panel.levels(mu,n);scale=panel.levels(sd,n);x=torch.as_tensor(((enc-levels)/scale)[None],device=dev,dtype=torch.float32)
  with torch.no_grad():z0=model.encode(x).detach()
  gen=torch.Generator(device='cpu').manual_seed(3407+int(mid.lstrip('M')));prob=float(torch.cos(torch.rand(1,generator=gen)*np.pi/2).item());nm=max(1,min(z0.shape[-1],round(z0.shape[-1]*prob)));priority=torch.rand(z0.shape[-1],generator=gen);ranks=torch.argsort(torch.argsort(priority));mar=(ranks<nm).to(dev).reshape(1,1,-1)
  for mode,allowed in [('all_valid_tokens',torch.ones_like(z0)),('mar_mask',mar.expand_as(z0).to(z0.dtype))]:
   for objective,lam,budget in [('pure_sticking',0.,PURE),('preserve_lambda_1',1.,TRADE)]:
    z=z0.clone().detach().requires_grad_(True);opt=torch.optim.Adam([z],lr=LR)
    for it in range(budget+1):
     dec=model.decode(z)[0].double();y=dec*torch.as_tensor(scale,device=dev,dtype=torch.float64)+torch.as_tensor(levels,device=dev,dtype=torch.float64);w=candidate.world(y);p=supports(w.unsqueeze(0))[0]
     v=(p[1:,:,[0,2]]-p[:-1,:,[0,2]])*20;sel=torch.as_tensor(edge,device=dev);stick=torch.sqrt(v[sel].square().mean());recon=torch.sqrt(((w-torch.as_tensor(ref,device=dev,dtype=torch.float64))**2).mean())
     wn=w.detach().cpu().numpy();sc=panel.score(wn,ref);predpad=panel.support(wn);air_speed=norm(np.diff(predpad,axis=0)[height])*20 if height.any() else np.asarray([]);swing_speed=norm(np.diff(predpad,axis=0)[swing])*20 if swing.any() else np.asarray([]);rv=np.diff(wn[:,0][:,[0,2]],axis=0);gtv=np.diff(ref[:,0][:,[0,2]],axis=0)
     lengths=panel.bones(wn);length_error=lengths-np.asarray(fixed_lengths.LENGTHS)[None]
     disp=wn[-1,0,[0,2]]-wn[0,0,[0,2]];gtdisp=ref[-1,0,[0,2]]-ref[0,0,[0,2]]
     row=dict(arm='intrinsic',motion_id=mid,mask_mode=mode,objective=objective,iteration=it,budget=budget,lambda_recon=lam,learning_rate=LR,mask_probability=prob,mask_token_indices=torch.where(mar[0,0])[0].cpu().tolist(),stick_rms_cm_s=float(stick.detach()*100),recon_world_rmse_cm=float(recon.detach()*100),drift_cm=float(sc['drift']),drift_error_cm=float(sc['drift_err']),jitter_mm=float(sc['jitter']),jitter_error_mm=float(sc['jitter_err']),root_velocity_rmse_cm_s=float(sc['rootvel']),root_speed_m_s=float(norm(rv).mean()*20),gt_root_speed_m_s=float(norm(gtv).mean()*20),root_travel_m=float(norm(rv*20).sum()/20),root_displacement_m=float(np.linalg.norm(disp)),root_displacement_error_cm=float(np.linalg.norm(disp-gtdisp)*100),whole_body_speed_m_s=float(norm(np.diff(wn,axis=0)).mean()*20),upper_body_speed_m_s=float(norm(np.diff(wn[:,12:],axis=0)).mean()*20),swing_foot_speed_m_s=float(swing_speed.mean()) if len(swing_speed) else np.nan,airborne_foot_speed_m_s=float(air_speed.mean()) if len(air_speed) else np.nan,airborne_foot_speed_gt_m_s=float(norm(np.diff(gtpad,axis=0)[height]).mean()*20) if height.any() else np.nan,airborne_lift_cm=float(np.maximum(predpad[:-1,:,1],predpad[1:,:,1])[height].mean()*100) if height.any() else np.nan,bone_length_rmse_mm=float(np.sqrt(np.mean(length_error**2))*1000),bone_rmse_recording_cm=float(sc['bone']),ground_penetration_mean_mm=float(np.maximum(-predpad[...,1],0).mean()*1000),ground_penetration_peak_mm=float(np.maximum(-predpad[...,1],0).max()*1000),latent_displacement_norm=float((z.detach()-z0).norm()),latent_displacement_relative=float((z.detach()-z0).norm()/z0.norm().clamp_min(1e-8)),**stats(y))
     if it==0:base_stick=float(stick.detach()*100);base_recon=float(recon.detach()*100);row['baseline_stick_cm_s']=base_stick;row['baseline_recon_cm']=base_recon
     else:row['baseline_stick_cm_s']=base_stick;row['baseline_recon_cm']=base_recon
     rows.append(row)
     if it==budget:break
     obj=stick/max(base_stick,.01)+lam*recon/max(base_recon,.01);g=torch.autograd.grad(obj,z)[0]*allowed;opt.zero_grad(set_to_none=True);z.grad=g;opt.step()
     with torch.no_grad():z.copy_(z0+(z-z0)*allowed)
    print('optimized intrinsic',mid,mode,objective,flush=True)
 with (OUT/'optimization_trajectories.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (OUT/'optimization_config.json').write_text(json.dumps(dict(motions=MOTIONS,pure_sticking_steps=PURE,preserve_steps=TRADE,lambda_recon=1.,learning_rate=LR,optimizer='Adam latent only; AE frozen',matched_mask='3407+motion ID deterministic cosine-time/priority mask'),indent=2)+'\n')
 print('wrote',len(rows))
if __name__=='__main__':main()
