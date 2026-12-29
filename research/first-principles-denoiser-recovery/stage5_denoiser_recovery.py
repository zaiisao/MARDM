#!/usr/bin/env python3
"""Frozen MARDM denoiser recovery probes on the saved Stage 4 panels.
Runs no optimizer and never changes model weights. See REPORT.md for scope.
"""
import argparse,csv,hashlib,math,pathlib,sys,gzip
import numpy as np, torch
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'research/first-principles-ae-recovery'))
from stage3_ae_recovery import (C,VAR,SCALES,episodes,select_archived,make_corruption,get_geometry,make_likelihood,viterbi_plans,motion_metrics,support_points_world,prescribed_support_velocity)


def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');p.add_argument('--sources-per-panel',type=int,default=4);p.add_argument('--draws',type=int,default=3);p.add_argument('--checkpoint',default='/disk2/janine/mardm_diffgen_physics_100/C/step_0000.pt');p.add_argument('--out',default='research/first-principles-denoiser-recovery/results');p.add_argument('--input-dir',default='/disk2/janine/physmard_ae_recovery/input');p.add_argument('--ae',default='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar');p.add_argument('--dataset',default='/disk1/jaehoon/motion-diffusion-model-dataset/HumanML3D');p.add_argument('--grad-all-contexts',action='store_true');p.add_argument('--trajectory-extension',action='store_true');p.add_argument('--gradient-only',action='store_true');p.add_argument('--jvp-sources-per-panel',type=int,default=4);a=p.parse_args()
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;dev=torch.device(a.device)
 from models.AE import AE_models
 from models.MARDM import MARDM_models
 from models.foot_contact import ContactModel
 from utils.motion_process import recover_from_ric
 from models.physical_likelihood import physical_nll
 import clip
 with np.load(pathlib.Path(a.input_dir)/'recorded_panel_64.npz',allow_pickle=False) as q:ric=q['ric'];lens=q['lengths'];ids=q['motion_ids']
 with np.load(pathlib.Path(a.input_dir)/'obs_recorded.npz',allow_pickle=False) as q:obs={k:q[k] for k in q.files}
 assert np.array_equal(ids,obs['motion_ids']) and np.array_equal(lens,obs['lengths'])
 mean=np.load(pathlib.Path(a.input_dir)/'Mean.npy').astype('float32');std=np.load(pathlib.Path(a.input_dir)/'Std.npy').astype('float32')
 ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False,mmap=True)
 h=hashlib.sha256(pathlib.Path(a.checkpoint).read_bytes()).hexdigest();print('checkpoint sha',h,flush=True)
 post=ContactModel();m=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',temporal_stride=4,contact_model=post).to(dev).eval()
 missing,unexpected=m.load_state_dict(ck['mardm'],strict=False);assert not unexpected and all(k.startswith('clip_model.') for k in missing),(missing,unexpected)
 m.requires_grad_(False);del ck;print('physical_embed norm',float(m.DiffMLPs.net.physical_embed.weight.norm()),'diffusion steps',m.DiffMLPs.train_diffusion.num_timesteps,flush=True)
 diff=m.DiffMLPs.train_diffusion
 # Exact supplied-noisy-input wrapper parity with the native training_losses path.
 torch.manual_seed(3407);xx=torch.randn(2,512,device=dev);ee=torch.randn_like(xx);tt=torch.tensor([0,diff.num_timesteps-1],device=dev);ctx=torch.randn(2,1024,device=dev);pc0=torch.zeros(2,68,device=dev);kw={'c':ctx,'physical_condition':pc0};native=diff.training_losses(m.DiffMLPs.net,xx,tt,model_kwargs=kw,noise=ee);xt0=diff.q_sample(xx,tt,noise=ee);manual=diff._vb_terms_bpd(m.DiffMLPs.net,xx,xt0,tt,clip_denoised=False,model_kwargs=kw);torch.testing.assert_close(native['loss'],manual['output']*diff.num_timesteps,rtol=2e-5,atol=2e-5);torch.testing.assert_close(native['pred_xstart'],manual['pred_xstart'],rtol=1e-6,atol=1e-6);print('native VLB wrapper parity: PASS; max loss error',float((native['loss']-manual['output']*diff.num_timesteps).abs().max()),flush=True)
 ae=AE_models['AE_Model'](input_width=67).to(dev).eval();ac=torch.load(a.ae,map_location=dev,weights_only=False);ae.load_state_dict(ac['ae']);del ac;ae.requires_grad_(False)
 mean_t=torch.as_tensor(mean,device=dev);std_t=torch.as_tensor(std,device=dev);geom_np=get_geometry();like=make_likelihood(dev)
 selected=[]
 for panel in ('archived','diagnostic'):
  states=obs['states_ind'] if panel=='archived' else viterbi_plans(ric,lens,geom_np,None,None,dev)
  sel=select_archived(ids,lens,states)
  selected.append((panel,states,list(sel.items())[:a.sources_per_panel]))
 print('panel counts',[(x,len(y)) for x,y,_ in selected],flush=True)
 rows=[];grads=[];traj_grads=[];traj_jvp=[];ts=([0,12,40,49] if a.gradient_only else [0,1,4,12,24,40,49])
 capcache={}
 def caption(mid):
  sid=mid.decode() if isinstance(mid,(bytes,np.bytes_)) else str(mid);path=pathlib.Path(a.dataset)/'texts'/f'{sid}.txt'
  lines=path.read_text(errors='ignore').splitlines();caps=[z.split('#')[0].strip() for z in lines if z.strip()]
  return caps[0] if caps else ''
 def encode(raw,n):
  x=torch.as_tensor(((raw[None]-mean)/std),device=dev,dtype=torch.float32);x[:,n:]=0
  with torch.no_grad():return ae.encode(x).transpose(1,2)
 def get_world(z,n):
  # z [1,L,D]; output raw native RIC -> world joints.
  with torch.no_grad(): raw=ae.decode(z.transpose(1,2))*std_t+mean_t
  return recover_from_ric(raw.float(),22)[0,:n].detach().cpu().numpy()
 for panel,states_all,items in selected:
  for source_rank,(sid,(i,ep)) in enumerate(items):
   n=int(lens[i]);stfull=states_all[i:i+1].astype(np.int64);st=stfull[0,:,:n];clean=ric[i:i+1].copy();cap=caption(ids[i]);text=m.encode_text([cap]);
   if not cap: raise RuntimeError(f'missing caption for {ids[i]}')
   zc=encode(clean[0],n);wc=recover_from_ric(torch.as_tensor(clean[:,:n],device=dev),22)[0].detach().cpu().numpy();geom=torch.as_tensor(geom_np.reshape(1,12),device=dev)
   contact=torch.as_tensor(stfull,device=dev);cond=m.contact_condition(geom,contact,zc.shape[1]);valid=(torch.arange(zc.shape[1],device=dev)<(n+3)//4)
   clean_world_cache={}
   cases=[('clean',0)]+[(k,s) for k in ('foot_drift','root_drift','foot_jitter','root_jitter') for s in (-1,1)]
   for kind,sign in cases:
    corr=clean.copy()
    if kind!='clean':corr[0,:n],_=make_corruption(clean[0,:n],n,st,ep[1],ep,kind,sign)
    zx=encode(corr[0],n);wx=recover_from_ric(torch.as_tensor(corr[:,:n],device=dev),22)[0].detach().cpu().numpy()
    episode_idx=torch.arange(ep[0]//4,(ep[0]+6)//4+1,device=dev).clamp(max=zc.shape[1]-1).unique()
    clean_ae_world=get_world(zc,n);corrupt_ae_world=get_world(zx,n)
    for context in ('full_mask','local_mask','training_mask','oracle_context'):
     if context=='full_mask':idx=torch.where(valid)[0]
     elif context=='training_mask':
      from utils.train_utils import cosine_schedule
      gg=torch.Generator(device=dev);gg.manual_seed(81001+int(i)*97+len(kind)*31+sign)
      u=torch.rand(1,generator=gg,device=dev);count=max(len(episode_idx),int(torch.round(valid.sum()*cosine_schedule(u)[0]).item()))
      rank=torch.rand(zc.shape[1],generator=gg,device=dev).masked_fill(~valid,1e5).argsort().argsort();idx=torch.unique(torch.cat((episode_idx,torch.where(rank<count)[0])))
     else:idx=episode_idx
     keep=torch.ones_like(valid);keep[idx]=False
     context_base=zc if context=='oracle_context' else zx
     ctx_src=torch.where(keep[None,:,None],context_base,m.mask_latent.expand_as(context_base))
     ctx_src_clean=torch.where(keep[None,:,None],zc,m.mask_latent.expand_as(zc))
     mask=~valid[None]
     cc=m.forward(ctx_src,text,mask)[0,idx]
     cclean=m.forward(ctx_src_clean,text,mask)[0,idx]
     pc=cond[0,idx]
     for tval in ts:
      for draw in range(1 if a.gradient_only else a.draws):
       gen=torch.Generator(device=dev);gen.manual_seed(501000+int(i)*1009+sign*13+draw*71+tval*17+(0 if context=='full_mask' else 991))
       eps=torch.randn((len(idx),512),generator=gen,device=dev)
       # Common Gaussian noise; corruption source and clean source remain separate.
       tt=torch.full((len(idx),),tval,dtype=torch.long,device=dev)
       xt=diff.q_sample(zx[0,idx],tt,noise=eps);xtc=diff.q_sample(zc[0,idx],tt,noise=eps)
       with torch.no_grad():
        pred=diff.p_mean_variance(m.DiffMLPs.net,xt,tt,clip_denoised=False,model_kwargs={'c':cc,'physical_condition':pc})['pred_xstart']
        predc=diff.p_mean_variance(m.DiffMLPs.net,xtc,tt,clip_denoised=False,model_kwargs={'c':cclean,'physical_condition':pc})['pred_xstart']
       zassembled=zx.clone();zassembled[0,idx]=pred
       zcleanassembled=zc.clone();zcleanassembled[0,idx]=predc
       wout=get_world(zassembled,n);wcleanout=get_world(zcleanassembled,n)
       met=motion_metrics(wout,wc,st,ep,n)
       cleanmet=motion_metrics(wcleanout,wc,st,ep,n)
       # Actual training VLB at the externally supplied noisy input, with x0 prediction as the only variable.
       # For case B target is clean; case C target is the corrupted recording.
       if (a.grad_all_contexts or context=='local_mask') and tval in (0,12,40,49) and draw==0:
        pv=pred.detach().requires_grad_(True);target=zc[0,idx] # clean recorded latent is the target for every arm
        vb=diff._vb_terms_bpd(lambda _x,_t,**kw:pv,target,xt,tt,clip_denoised=False)['output']
        rec=(vb*math.log(2)*512*diff.num_timesteps/4).sum()
        zgrad=zx.detach().clone();zgrad[0,idx]=pv
        decoded_n=ae.decode(zgrad.transpose(1,2));decoded=decoded_n*std_t+mean_t
        variance=torch.exp(torch.as_tensor(diff.posterior_log_variance_clipped,device=dev)[tval]).reshape(1)
        parts=physical_nll(decoded_n,torch.tensor([n],device=dev),mean_t,std_t,geom,contact,like,variance,C)
        names=['velocity','height','pitch','penetration'];gp={k:torch.autograd.grad(v/4,pv,retain_graph=True)[0] for k,v in parts.items()}
        gtot=torch.autograd.grad(rec,pv,retain_graph=True)[0];gphys=torch.autograd.grad(sum(parts.values())/4,pv,retain_graph=True)[0]
        # Clean-reference world-space trajectory quadratics; sums over valid frames/joints/coordinates.
        wh=recover_from_ric(decoded.float(),22)[:,:n];wr=torch.as_tensor(wc[None],device=dev,dtype=wh.dtype)
        ep_err=wh-wr;ev_err=(wh[:,1:]-wh[:,:-1])-(wr[:,1:]-wr[:,:-1])
        lpos=.5*ep_err.square().sum()/(.010**2);lvel=.5*ev_err.square().sum()/6.498516929237361e-6
        gpos=torch.autograd.grad(lpos,pv,retain_graph=True)[0];gvel=torch.autograd.grad(lvel,pv,retain_graph=True)[0]
        if kind!='clean':
         vbc=diff._vb_terms_bpd(lambda _x,_t,**kw:pv,zx[0,idx],xt,tt,clip_denoised=False)['output'];recc=(vbc*math.log(2)*512*diff.num_timesteps/4).sum();gcor=torch.autograd.grad(recc,pv)[0]
        else:gcor=gtot
        def cosine(a,b):return float(torch.sum(a*b)/(a.norm()*b.norm()+1e-12))
        recovery=(zc[0,idx]-pred.detach());denoise_ref=(predc.detach()-pred.detach())
        grads.append(dict(panel=panel,source=sid,kind=kind,sign=sign,case='A_clean_source_clean_target' if kind=='clean' else 'B_corrupt_source_clean_target',context=context,t=tval,alpha_bar=float(diff.alphas_cumprod[tval]),posterior_variance=float(variance),loss_recon=float(rec.detach()),loss_physical=sum(float(x.detach()) for x in parts.values()),loss_physical_training_reduction=sum(float(x.detach()) for x in parts.values())/4,grad_recon_norm=float(gtot.norm()),grad_recon_corrupt_target_norm=float(gcor.norm()),cos_neg_corrupt_target_recovery=cosine(-gcor,recovery),cos_corrupt_recon_phys=cosine(gcor,gphys),corrupt_target_gradient_norm_ratio=float(gphys.norm()/(gcor.norm()+1e-12)),grad_phys_norm=float(gphys.norm()),grad_ratio=float(gphys.norm()/(gtot.norm()+1e-12)),grad_velocity_norm=float(gp['velocity'].norm()),grad_height_norm=float(gp['height'].norm()),grad_pitch_norm=float(gp['pitch'].norm()),grad_penetration_norm=float(gp['penetration'].norm()),cos_velocity_recovery=cosine(-gp['velocity'],recovery),cos_height_recovery=cosine(-gp['height'],recovery),cos_pitch_recovery=cosine(-gp['pitch'],recovery),cos_penetration_recovery=cosine(-gp['penetration'],recovery),cos_recon_phys=cosine(gtot,gphys),cos_neg_recon_recovery=cosine(-gtot,recovery),cos_neg_phys_recovery=cosine(-gphys,recovery),cos_neg_total_recovery=cosine(-gtot-gphys,recovery),cos_neg_recon_denoiser_pair=cosine(-gtot,denoise_ref),cos_neg_phys_denoiser_pair=cosine(-gphys,denoise_ref),cos_nonvelocity_recovery=cosine(-(gp['height']+gp['pitch']+gp['penetration']),recovery)))
        if a.trajectory_extension:
         modes=[('unweighted',1.)]+([('endpoint_weighted',float(diff.num_timesteps))] if tval==0 else [])
         for mode,endpoint_scale in modes:
          gp_use=endpoint_scale*gpos;gv_use=endpoint_scale*gvel
          aug={'A0':gtot,'A1':gtot+gphys,'B0':gtot+gv_use,'B1':gtot+gv_use+gphys,'C0':gtot+gp_use,'C1':gtot+gp_use+gphys,'D0':gtot+gp_use+gv_use,'D1':gtot+gp_use+gv_use+gphys}
          for arm,ga in aug.items():
           # Gradient magnitudes/directions are diagnostic; no model parameters are changed.
           traj_grads.append(dict(panel=panel,source=sid,kind=kind,sign=sign,context=context,t=tval,draw=draw,arm=arm,scale_mode=mode,endpoint_multiplier=endpoint_scale,
            loss_latent_vlb=float(rec.detach()),loss_position_quadratic=float(lpos.detach()),loss_velocity_quadratic=float(lvel.detach()),loss_physical=sum(float(x.detach()) for x in parts.values())/4,
            grad_recon_norm=float(gtot.norm()),grad_position_norm=float(gpos.norm()),grad_velocity_norm=float(gvel.norm()),grad_physical_norm=float(gphys.norm()),grad_total_norm=float(ga.norm()),
            ratio_pos_recon=float(gpos.norm()/(gtot.norm()+1e-12)),ratio_vel_recon=float(gvel.norm()/(gtot.norm()+1e-12)),ratio_phys_recon=float(gphys.norm()/(gtot.norm()+1e-12)),
            cosine_recon_phys=cosine(gtot,gphys),cosine_recon_position=cosine(gtot,gpos),cosine_recon_velocity=cosine(gtot,gvel),
            cosine_negative_recon_recovery=cosine(-gtot,recovery),cosine_negative_position_recovery=cosine(-gpos,recovery),cosine_negative_velocity_recovery=cosine(-gvel,recovery),cosine_negative_physics_recovery=cosine(-gphys,recovery),cosine_negative_total_recovery=cosine(-ga,recovery),
            projection_negative_total_on_recovery=float(torch.sum(-ga*recovery)/(recovery.norm()+1e-12)),orthogonal_gradient_norm=float((ga-((ga*recovery).sum()/(recovery.square().sum()+1e-12))*recovery).norm())))
           if arm in ('B1','C1','D1'):
            gr={'B1':gtot+gv_use,'C1':gtot+gp_use,'D1':gtot+gp_use+gv_use}[arm];alpha=float(gr.norm()/(gtot.norm()+1e-12));gmatch=alpha*gtot+gphys
            traj_grads.append(dict(panel=panel,source=sid,kind=kind,sign=sign,context=context,t=tval,draw=draw,arm=arm+'_normmatched',scale_mode=mode,endpoint_multiplier=endpoint_scale,
             loss_latent_vlb=float(rec.detach()),loss_position_quadratic=float(lpos.detach()),loss_velocity_quadratic=float(lvel.detach()),loss_physical=sum(float(x.detach()) for x in parts.values())/4,
             grad_recon_norm=float(gtot.norm()),grad_position_norm=float(gpos.norm()),grad_velocity_norm=float(gvel.norm()),grad_physical_norm=float(gphys.norm()),grad_total_norm=float(gmatch.norm()),reconstruction_norm_match_scale=alpha,
             ratio_pos_recon=float(gpos.norm()/(gtot.norm()+1e-12)),ratio_vel_recon=float(gvel.norm()/(gtot.norm()+1e-12)),ratio_phys_recon=float(gphys.norm()/(gtot.norm()+1e-12)),
             cosine_recon_phys=cosine(gtot,gphys),cosine_recon_position=cosine(gtot,gpos),cosine_recon_velocity=cosine(gtot,gvel),cosine_negative_recon_recovery=cosine(-gtot,recovery),cosine_negative_position_recovery=cosine(-gpos,recovery),cosine_negative_velocity_recovery=cosine(-gvel,recovery),cosine_negative_physics_recovery=cosine(-gphys,recovery),cosine_negative_total_recovery=cosine(-gmatch,recovery),projection_negative_total_on_recovery=float(torch.sum(-gmatch*recovery)/(recovery.norm()+1e-12)),orthogonal_gradient_norm=float((gmatch-((gmatch*recovery).sum()/(recovery.square().sum()+1e-12))*recovery).norm())))
           if a.trajectory_extension and source_rank<a.jvp_sources_per_panel and context=='local_mask' and sign==1 and kind!='clean' and tval in (12,40):
            # Recompute the exact same deterministic denoiser map with gradients to its noisy input.
            xk=xt.detach().requires_grad_(True)
            def denoise_fn(v):return diff.p_mean_variance(m.DiffMLPs.net,v,tt,clip_denoised=False,model_kwargs={'c':cc,'physical_condition':pc})['pred_xstart']
            pg=denoise_fn(xk)
            if not torch.allclose(pg.detach(),pred.detach(),rtol=1e-5,atol=1e-5):raise RuntimeError('trajectory JVP denoiser replay mismatch')
            gx=torch.autograd.grad(pg,xk,grad_outputs=ga.detach(),retain_graph=True)[0]
            def rmsgrad(v):return v.square().mean().sqrt().clamp_min(1e-12)
            direct_step=-ga.detach()/rmsgrad(ga.detach())*.001
            input_step=-gx/rmsgrad(gx)*.001
            _,jv=torch.autograd.functional.jvp(denoise_fn,(xk,),(input_step,),create_graph=False,strict=False)
            med_step=jv/rmsgrad(jv)*.001
            def metric_for(step):
             zz=zx.detach().clone();zz[0,idx]=pred.detach()+step
             with torch.no_grad():ww=recover_from_ric(ae.decode(zz.transpose(1,2))*std_t+mean_t,22)[0,:n].cpu().numpy()
             return motion_metrics(ww,wc,st,ep,n),ww
            base_met,wb=metric_for(torch.zeros_like(direct_step));direct_met,wd=metric_for(direct_step);med_met,wm=metric_for(med_step)
            def root_relative_error(w):
             pp,_,_=support_points_world(w,geom_np,n);rr,_,_=support_points_world(wc,geom_np,n)
             landmark=np.where(st[ep[1],:n]>=5,2,1);sup=np.stack([pp[ep[1],t,landmark[t]] for t in range(n)]);refsup=np.stack([rr[ep[1],t,landmark[t]] for t in range(n)])
             edges=np.arange(ep[0],ep[0]+6);rooterr=(np.diff(w[:n,0][:,[0,2]],axis=0)-np.diff(wc[:n,0][:,[0,2]],axis=0))[edges]*20.
             relerr=(np.diff(sup-w[:n,0],axis=0)-np.diff(refsup-wc[:n,0],axis=0))[edges][:,[0,2]]*20.
             return float(np.sqrt(np.mean(rooterr**2))),float(np.sqrt(np.mean(relerr**2)))
            br,bl=root_relative_error(wb);dr,dl=root_relative_error(wd);mr,ml=root_relative_error(wm)
            epsfd=1.;
            with torch.no_grad():fd=(denoise_fn(xk+epsfd*input_step)-denoise_fn(xk-epsfd*input_step))/(2*epsfd)
            traj_jvp.append(dict(panel=panel,source=sid,kind=kind,sign=sign,context=context,t=tval,arm=arm,scale_mode='unweighted',checkpoint_sha256=h,
             input_vjp_norm=float(gx.norm()),direct_latent_step_rms=float(direct_step.square().mean().sqrt()),raw_jvp_rms=float(jv.square().mean().sqrt()),mediated_latent_step_rms=float(med_step.square().mean().sqrt()),
            jvp_finite_difference_relative_error=float((fd-jv).norm()/(jv.norm()+1e-12)),direct_mediated_latent_cosine=cosine(direct_step,med_step),base_stick_rms=base_met['target_stick_support_speed_rms_m_s'],direct_stick_rms=direct_met['target_stick_support_speed_rms_m_s'],mediated_stick_rms=med_met['target_stick_support_speed_rms_m_s'],
            base_body_velocity_rmse=base_met['world_vel_rmse_h_all'],direct_body_velocity_rmse=direct_met['world_vel_rmse_h_all'],mediated_body_velocity_rmse=med_met['world_vel_rmse_h_all'],base_root_trajectory_rmse=base_met['root_traj_rmse_h'],direct_root_trajectory_rmse=direct_met['root_traj_rmse_h'],mediated_root_trajectory_rmse=med_met['root_traj_rmse_h'],base_root_velocity_error=br,direct_root_velocity_error=dr,mediated_root_velocity_error=mr,base_relative_foot_velocity_error=bl,direct_relative_foot_velocity_error=dl,mediated_relative_foot_velocity_error=ml,base_root_relative_joint_velocity=base_met['root_relative_joint_vel_rmse_h'],direct_root_relative_joint_velocity=direct_met['root_relative_joint_vel_rmse_h'],mediated_root_relative_joint_velocity=med_met['root_relative_joint_vel_rmse_h'],base_outside_excursion=base_met['outside_interval_max_excursion_m'],direct_outside_excursion=direct_met['outside_interval_max_excursion_m'],mediated_outside_excursion=med_met['outside_interval_max_excursion_m']))
       # Paired corruption response relative to the matched clean-input denoiser and AE-only pair.
       edges=np.arange(ep[0],ep[0]+6);side=ep[1]
       def velocities(w):
        pts,_,_=support_points_world(w,geom_np,n);sv=prescribed_support_velocity(pts,st,n)[side,edges][:,[0,2]];rv=np.diff(w[:n,0][:,[0,2]],axis=0)[edges]*20.;return sv,rv,sv-rv
       pred_sv,pred_rv,pred_rel=velocities(wout);clean_sv,clean_rv,clean_rel=velocities(wcleanout);ae_sv,ae_rv,ae_rel=velocities(corrupt_ae_world);base_sv,base_rv,base_rel=velocities(clean_ae_world)
       def retained(delta,base):return float(np.sum(delta*base)/(np.sum(base*base)+1e-12))
       pair_sv=pred_sv-clean_sv;pair_rv=pred_rv-clean_rv;pair_rel=pred_rel-clean_rel;ae_dsv=ae_sv-base_sv;ae_drv=ae_rv-base_rv;ae_drel=ae_rel-base_rel
       rms=lambda x:float(np.sqrt(np.mean(np.sum(x**2,axis=-1))))
       if not a.gradient_only:
        row=dict(panel=panel,source=sid,row=i,caption=cap,kind=kind,sign=sign,episode_start=ep[0],target_side=side,context=context,t=tval,draw=draw,valid_tokens=int(valid.sum()),predicted_tokens=len(idx),clean_input_world_pos_rmse=cleanmet['world_pos_rmse_all'],corrupt_pred_world_pos_rmse=met['world_pos_rmse_all'],pred_target_stick_rms=met['target_stick_support_speed_rms_m_s'],clean_pred_target_stick_rms=cleanmet['target_stick_support_speed_rms_m_s'],pred_body_horizontal_vel_rmse=met['world_vel_rmse_h_all'],clean_pred_body_horizontal_vel_rmse=cleanmet['world_vel_rmse_h_all'],pred_root_traj_rmse=met['root_traj_rmse_h'],clean_pred_root_traj_rmse=cleanmet['root_traj_rmse_h'],pred_root_relative_joint_speed=met['root_relative_joint_speed_m_s'],pred_air_speed=met['air_foot_speed_m_s'],pred_root_path_change=met['root_path_change_m'])
        row.update(ae_corruption_support_rms=rms(ae_dsv),denoised_pair_support_rms=rms(pair_sv),support_corruption_retained_projection=retained(pair_sv,ae_dsv),root_corruption_retained_projection=retained(pair_rv,ae_drv),relative_foot_corruption_retained_projection=retained(pair_rel,ae_drel),paired_root_delta_rms=rms(pair_rv),paired_relative_foot_delta_rms=rms(pair_rel));rows.append(row)
   print('completed',panel,sid,flush=True)
 out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
 schedule=[]
 for t in range(diff.num_timesteps):
  av=float(diff.alphas_cumprod[t]);pv=float(torch.exp(torch.as_tensor(diff.posterior_log_variance_clipped[t])))
  schedule.append(dict(t=t,alpha_bar=av,snr=av/max(1-av,1e-30),posterior_variance=pv,physical_precision=C/pv,vlb_multiplier=diff.num_timesteps,vlb_branch='decoder_nll' if t==0 else 'kl'))
 with (out/'stage5_diffusion_schedule.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=schedule[0]);w.writeheader();w.writerows(schedule)
 if a.trajectory_extension:
  if grads:
   with gzip.open(out/'stage5_gradient_per_source.csv.gz','wt',newline='') as f:w=csv.DictWriter(f,fieldnames=grads[0]);w.writeheader();w.writerows(grads)
  for name,data in [('stage5_trajectory_gradients_per_source.csv.gz',traj_grads),('stage5_trajectory_jvp_per_source.csv.gz',traj_jvp)]:
   if data:
    with gzip.open(out/name,'wt',newline='') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)));w.writeheader();w.writerows(data)
 else:
  for name,data in [('stage5_natural_per_source.csv.gz',rows),('stage5_gradient_per_source.csv.gz',grads)]:
   with gzip.open(out/name,'wt',newline='') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
 print('wrote',len(rows),'natural rows,',len(grads),'base gradient rows,',len(traj_grads),'trajectory gradient rows and',len(traj_jvp),'JVP rows')
if __name__=='__main__':main()
