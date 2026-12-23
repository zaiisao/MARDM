"""Extended frozen-decoder sticking optimization; no AE parameter updates."""
import csv,sys,json
from pathlib import Path
import numpy as np,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.AE import AE_models
import motion67,panel
from gradient import world,supports
from offline_analysis import prepare,batches,ROOT,OUT,DATA
ARMS=('native','cawd','motion67');PURE_STEPS=60;TRADE_STEPS=40;LR=.03;LAMBDAS=(.03,.1,.3,1.,3.,10.)

def mar_allowed(mid,z,device):
 l=z.shape[-1];gen=torch.Generator(device='cpu').manual_seed(3407+int(mid.lstrip('M')));prob=float(torch.cos(torch.rand(1,generator=gen)*np.pi/2).item());n=max(1,min(l,round(l*prob)));pri=torch.rand(l,generator=gen);rank=torch.argsort(torch.argsort(pri));mask=(rank<n).to(device).reshape(1,1,l);return mask,prob

def outputs(w,ref,edge,air):
 p=supports(w);pv=(p[:,1:,...][:,:,:,[0,2]]-p[:,:-1,...][:,:,:,[0,2]])*20;sel=torch.as_tensor(edge,device=w.device)
 stick=pv[:,sel];rw=w[0].detach().cpu().numpy();rr=ref
 rootv=np.diff(rw[:,0],axis=0)*20; rootsp=np.linalg.norm(rootv[:,[0,2]],axis=-1)
 bones=panel.bones(rw)-panel.bones(rr);pad=panel.support(rw)
 gtpad=panel.support(rr);swing=air['swing'];height_air=air['height'];gt_air_speed=np.linalg.norm(np.diff(gtpad,axis=0)[height_air],axis=-1)*20;gt_swing_speed=np.linalg.norm(np.diff(gtpad,axis=0)[swing],axis=-1)*20
 pred_air_speed=np.linalg.norm(np.diff(pad,axis=0)[height_air],axis=-1)*20;pred_swing_speed=np.linalg.norm(np.diff(pad,axis=0)[swing],axis=-1)*20
 pen=np.maximum(-pad[...,1],0)
 return dict(stick_rms_cm_s=float(torch.sqrt(stick.square().mean()).detach()*100),stick_mean_cm_s=float(torch.linalg.norm(stick,dim=-1).mean().detach()*100),
  recon_world_rmse_cm=float(np.sqrt(np.mean((rw-rr)**2))*100),root_speed_m_s=float(rootsp.mean()),gt_root_speed_m_s=float(np.linalg.norm(np.diff(rr[:,0][:,[0,2]],axis=0)*20,axis=-1).mean()),root_speed_bias_cm_s=float((rootsp.mean()-np.linalg.norm(np.diff(rr[:,0][:,[0,2]],axis=0)*20,axis=-1).mean())*100),root_travel_m=float(rootsp.sum()/20),root_displacement_m=float(np.linalg.norm(rw[-1,0,[0,2]]-rw[0,0,[0,2]])),gt_root_displacement_m=float(np.linalg.norm(rr[-1,0,[0,2]]-rr[0,0,[0,2]])),root_displacement_error_cm=float(np.linalg.norm((rw[-1,0,[0,2]]-rw[0,0,[0,2]])-(rr[-1,0,[0,2]]-rr[0,0,[0,2]]))*100),
  airborne_foot_speed_pred_m_s=float(pred_air_speed.mean()) if len(pred_air_speed) else np.nan,airborne_foot_speed_gt_m_s=float(gt_air_speed.mean()) if len(gt_air_speed) else np.nan,airborne_lift_pred_cm=float(np.maximum(pad[:-1,:,1],pad[1:,:,1])[height_air].mean()*100) if height_air.any() else np.nan,airborne_lift_gt_cm=float(np.maximum(gtpad[:-1,:,1],gtpad[1:,:,1])[height_air].mean()*100) if height_air.any() else np.nan,swing_foot_speed_pred_m_s=float(pred_swing_speed.mean()) if len(pred_swing_speed) else np.nan,swing_foot_speed_gt_m_s=float(gt_swing_speed.mean()) if len(gt_swing_speed) else np.nan,
  bone_length_rmse_cm=float(np.sqrt(np.mean(bones**2))*100),ground_penetration_mean_mm=float(pen.mean()*1000),ground_penetration_peak_mm=float(pen.max()*1000))
def main():
 dev=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');hist=np.load('/home/sogang/jaehoon/MARDM/cawd_bottleneck_workspace/research/bwdr_phase_separated_ae/results/E_native_step10000_predictions.npz')
 candidates=[]
 for mid0,raw0,n0 in zip(hist['motion_ids'],hist['reference'],hist['lengths']):
  mid=str(mid0);n=int(n0)//4*4;ref=panel.ric(raw0[:n]);pad=panel.support(ref);m=panel.plant(pad,10);_,_,_,_,sw=panel.refdata(ref)
  if m.any() and sw.any():
   edge=np.zeros((n-1,2),bool)
   for j,q in enumerate(m):
    for foot in np.where(q)[0]:edge[j:j+10,foot]=True
   height_air=(pad[:-1,:,1]>.08)&(pad[1:,:,1]>.08)&~edge;air={'swing':sw,'height':height_air};candidates.append((mid,raw0[:n].astype(np.float64),ref,m,edge,air))
  if len(candidates)==4:break
 out=[]
 for arm in ARMS:
  stat=np.load(OUT/arm/'normalizer.npz');mu=stat['mean'];sd=stat['std'];model=AE_models['AE_Model'](input_width=67).to(dev).eval();model.load_state_dict(torch.load(OUT/arm/'ae_step10000.pt',map_location=dev,weights_only=False)['model']);model.requires_grad_(False)
  for mid,raw,ref,plants,edge,air in candidates:
   x=prepare(raw,arm,mu,sd,dev)
   with torch.no_grad():z0=model.encode(x).detach()
   mar,prob=mar_allowed(mid,z0,dev)
   for mask_mode,allowed in [('all_valid_tokens',torch.ones_like(z0)),('mar_mask',mar.expand_as(z0).to(z0.dtype))]:
    with torch.no_grad():base=outputs(world(arm,model.decode(z0),mu,sd),ref,edge,air);s0=base['stick_rms_cm_s'];e0=base['recon_world_rmse_cm']
    # Pure sticking objective first, then an identical-budget reconstruction-preservation sweep.
    settings=[('pure_sticking',0.,PURE_STEPS)]+[(f'preserve_lambda_{lam:g}',lam,TRADE_STEPS) for lam in LAMBDAS]
    for name,lam,nsteps in settings:
     z=z0.detach().clone().requires_grad_(True);opt=torch.optim.Adam([z],lr=LR)
     for it in range(nsteps+1):
      w=world(arm,model.decode(z),mu,sd);vals=outputs(w,ref,edge,air)
      vals.update(dict(arm=arm,motion_id=mid,mask_mode=mask_mode,objective=name,lambda_recon=lam,iteration=it,budget=nsteps,learning_rate=LR,mar_mask_probability=prob,mar_mask_tokens=int(mar.sum()),latent_displacement_norm=float((z.detach()-z0).norm()),latent_displacement_relative=float((z.detach()-z0).norm()/max(float(z0.norm()),1e-8)),baseline_stick_cm_s=s0,baseline_recon_cm=e0))
      out.append(vals)
      if it==nsteps:break
      stick_norm=(torch.as_tensor(vals['stick_rms_cm_s'],device=dev)/max(s0,.01))
      recon_norm=torch.as_tensor(vals['recon_world_rmse_cm'],device=dev)/max(e0,.01)
      # Rebuild differentiable objective; outputs() is intentionally detached for logging.
      pp=supports(w); vv=(pp[:,1:,...][:,:,:,[0,2]]-pp[:,:-1,...][:,:,:,[0,2]])*20; stick=torch.sqrt(vv[:,torch.as_tensor(edge,device=dev)].square().mean())*100
      recon=torch.sqrt(((w-torch.as_tensor(ref[None],device=dev,dtype=w.dtype))**2).mean())*100
      obj=stick/max(s0,.01)+lam*recon/max(e0,.01)
      g=torch.autograd.grad(obj,z)[0]*allowed;opt.zero_grad(set_to_none=True);z.grad=g;opt.step()
      with torch.no_grad(): z.copy_(z0+(z-z0)*allowed)
     print('optimized',arm,mid,mask_mode,name,flush=True)
 outdir=OUT/'offline';outdir.mkdir(exist_ok=True)
 with (outdir/'optimization_trajectories.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 # Average convergence curves across the same four source motions.
 fig,axs=plt.subplots(1,2,figsize=(14,5))
 for mode in ['all_valid_tokens','mar_mask']:
  for arm in ARMS:
   sub=[r for r in out if r['mask_mode']==mode and r['arm']==arm and r['objective']=='pure_sticking']
   by={i:[] for i in range(PURE_STEPS+1)}
   for r in sub:by[r['iteration']].append(r['stick_rms_cm_s'])
   axs[0].plot(sorted(by),[np.mean(by[i]) for i in sorted(by)],label=f'{arm}/{mode}')
 axs[0].set(title='Pure sticking optimization',xlabel='optimizer step',ylabel='absolute sticking RMS (cm/s)');axs[0].grid(alpha=.3);axs[0].legend(fontsize=7)
 for mode in ['all_valid_tokens','mar_mask']:
  for arm in ARMS:
   for lam in [.1,1.,10.]:
    sub=[r for r in out if r['mask_mode']==mode and r['arm']==arm and r['objective']==f'preserve_lambda_{lam:g}' and r['iteration']==TRADE_STEPS]
    axs[1].scatter([np.mean([r['recon_world_rmse_cm'] for r in sub])],[np.mean([r['stick_rms_cm_s'] for r in sub])],label=f'{arm}/{mode}/λ{lam:g}')
 axs[1].set(title='Final sticking/reconstruction trade-off',xlabel='world reconstruction RMSE (cm)',ylabel='sticking RMS (cm/s)');axs[1].grid(alpha=.3);axs[1].legend(fontsize=6,ncol=2);fig.tight_layout();fig.savefig(outdir/'optimization_curves.png',dpi=170);plt.close(fig)
 for metric,filename,label in [('stick_rms_cm_s','optimization_sticking_curves.png','Sticking RMS (cm/s)'),('recon_world_rmse_cm','optimization_reconstruction_curves.png','World reconstruction RMSE (cm)')]:
  fig,axs=plt.subplots(2,3,figsize=(15,8),sharex=True)
  for ax,lam in zip(axs.flat,LAMBDAS):
   obj=f'preserve_lambda_{lam:g}'
   for arm in ARMS:
    for mode in ['all_valid_tokens','mar_mask']:
     sub=[r for r in out if r['mask_mode']==mode and r['arm']==arm and r['objective']==obj]
     means=[]
     for it in range(TRADE_STEPS+1):
      z=[float(r[metric]) for r in sub if int(r['iteration'])==it];means.append(np.mean(z) if z else np.nan)
     ax.plot(range(TRADE_STEPS+1),means,label=f'{arm}/{mode}',lw=1.2)
   ax.set_title(f'lambda={lam:g}');ax.grid(alpha=.25);ax.set_xlabel('optimizer step');ax.set_ylabel(label)
  axs[0,0].legend(fontsize=6);fig.tight_layout();fig.savefig(outdir/filename,dpi=160);plt.close(fig)
 (outdir/'optimization_config.json').write_text(json.dumps(dict(motions=[x[0] for x in candidates],all_masks='all valid latent tokens',mar_mask='same deterministic current-MAR cosine-time and priority-rank mask across arms',pure_sticking_steps=PURE_STEPS,preservation_steps=TRADE_STEPS,tradeoff_lambdas=list(LAMBDAS),objective='stick_rms/max(baseline_stick,0.01 cm/s) + lambda*world_rmse/max(baseline_world_rmse,0.01 cm)',optimizer='Adam on latent only',lr=LR,ae_weights_frozen=True),indent=2)+'\n')
 print('wrote',len(out),'optimization records')
if __name__=='__main__':main()
