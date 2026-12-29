#!/usr/bin/env python3
"""VJP/JVP check of the frozen denoiser Jacobian on Stage 4 corruption inputs."""
import csv,hashlib,pathlib,sys
import numpy as np,torch
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'research/first-principles-ae-recovery'))
from stage3_ae_recovery import C,make_corruption,get_geometry,make_likelihood,select_archived,support_points_world,prescribed_support_velocity,motion_metrics

def main():
 from models.AE import AE_models
 from models.MARDM import MARDM_models
 from models.foot_contact import ContactModel
 from models.physical_likelihood import physical_nll
 from utils.motion_process import recover_from_ric
 dev=torch.device('cuda:2');torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
 inp=pathlib.Path('/disk2/janine/physmard_ae_recovery/input');q=np.load(inp/'recorded_panel_64.npz');ric=q['ric'];lens=q['lengths'];ids=q['motion_ids'];o=np.load(inp/'obs_recorded.npz');states=o['states_ind'];mean=np.load(inp/'Mean.npy').astype('float32');std=np.load(inp/'Std.npy').astype('float32');mean_t=torch.tensor(mean,device=dev);std_t=torch.tensor(std,device=dev);geom_np=get_geometry();geom=torch.tensor(geom_np.reshape(1,12),device=dev)
 ckpath='/disk2/janine/mardm_diffgen_physics_100/C/step_0000.pt';ck=torch.load(ckpath,map_location='cpu',weights_only=False,mmap=True);h=hashlib.sha256()
 with open(ckpath,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 post=ContactModel();m=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',temporal_stride=4,contact_model=post).to(dev).eval();m.load_state_dict(ck['mardm'],strict=False);del ck;m.requires_grad_(False);ae=AE_models['AE_Model'](input_width=67).to(dev).eval();ac=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location=dev,weights_only=False);ae.load_state_dict(ac['ae']);del ac;ae.requires_grad_(False);like=make_likelihood(dev);diff=m.DiffMLPs.train_diffusion
 from stage3_ae_recovery import viterbi_plans
 diag=viterbi_plans(ric,lens,geom_np,None,None,dev);rows=[]
 for panel,ss in [('archived',states),('diagnostic',diag)]:
  sel=select_archived(ids,lens,ss)
  for sid,(i,ep) in list(sel.items())[:4]:
   n=int(lens[i]);st=ss[i:i+1].astype(np.int64);validst=st[0,:,:n]
   for kind in ('foot_drift','root_drift','foot_jitter','root_jitter'):
    cor=ric[i].copy();cor[:n],_=make_corruption(ric[i,:n],n,validst,ep[1],ep,kind,1)
    x=torch.tensor(((cor[None]-mean)/std),device=dev);x[:,n:]=0
    with torch.no_grad():z=ae.encode(x).transpose(1,2)
    idx=torch.arange(ep[0]//4,(ep[0]+6)//4+1,device=dev).clamp(max=z.shape[1]-1).unique();keep=torch.ones(z.shape[1],dtype=torch.bool,device=dev);keep[idx]=False;ctxin=torch.where(keep[None,:,None],z,m.mask_latent.expand_as(z));pad=torch.arange(z.shape[1],device=dev)[None]>=(n+3)//4
    import clip
    mid=ids[i].decode() if isinstance(ids[i],bytes) else str(ids[i]);cap=next(v.split('#')[0].strip() for v in (pathlib.Path('/disk1/jaehoon/motion-diffusion-model-dataset/HumanML3D/texts')/(mid+'.txt')).read_text().splitlines() if v.strip());text=m.encode_text([cap]);ctx=m.forward(ctxin,text,pad)[0,idx];pc=m.contact_condition(geom,torch.tensor(st,device=dev),z.shape[1])[0,idx]
    for ti in (12,40):
     t=torch.full((len(idx),),ti,dtype=torch.long,device=dev);g=torch.Generator(device=dev).manual_seed(999000+i*97+ti);eps=torch.randn((len(idx),512),generator=g,device=dev);xk=diff.q_sample(z[0,idx],t,eps).detach().requires_grad_(True)
     def fn(q):return diff.p_mean_variance(m.DiffMLPs.net,q,t,clip_denoised=False,model_kwargs={'c':ctx,'physical_condition':pc})['pred_xstart']
     pred=fn(xk);assembled=z.detach().clone();assembled[0,idx]=pred;decoded_n=ae.decode(assembled.transpose(1,2));decoded=decoded_n*std_t+mean_t;var=torch.exp(torch.as_tensor(diff.posterior_log_variance_clipped,device=dev)[ti]).reshape(1);parts=physical_nll(decoded_n,torch.tensor([n],device=dev),mean_t,std_t,geom,torch.tensor(st,device=dev),like,var,C);loss=sum(parts.values());g0,gk=torch.autograd.grad(loss,(pred,xk),retain_graph=True)
     tk=-gk/(gk.square().mean().sqrt()+1e-12);_,med=torch.autograd.functional.jvp(fn,(xk,),(tk,),create_graph=False,strict=False);direct=-g0;direct=direct/(direct.square().mean().sqrt()+1e-12)*1e-3;med_step=med/(med.square().mean().sqrt()+1e-12)*1e-3
     with torch.no_grad():
      epfd=1e-3;fd=(fn(xk+epfd*tk)-fn(xk-epfd*tk))/(2*epfd)
     ferr=float((fd-med).norm()/(med.norm()+1e-12));cos=float((direct*med).sum()/(direct.norm()*med.norm()+1e-12))
     def world(delta):
      zz=assembled.detach().clone();zz[0,idx]+=delta;return recover_from_ric(ae.decode(zz.transpose(1,2))*std_t+mean_t,22)[0,:n].cpu().numpy()
     wb=world(torch.zeros_like(med));wd=world(direct);wm=world(med_step)
     base_metrics={}
     for label,w in [('base',wb),('direct',wd),('denoiser_jacobian',wm)]:
      pts,_,_=support_points_world(w,geom_np,n);sv=prescribed_support_velocity(pts,validst,n)[ep[1],ep[0]:ep[0]+6][:,[0,2]];speed=float(np.linalg.norm(sv,axis=-1).mean());root=np.diff(w[:,0][:,[0,2]],axis=0)[ep[0]:ep[0]+6]*20;path=float(np.linalg.norm(np.diff(w[:,0][:,[0,2]],axis=0),axis=-1).sum());base_metrics[label]=(speed,float(np.linalg.norm(root,axis=-1).mean()),path)
     md=motion_metrics(wd,wb,validst,ep,n);mm=motion_metrics(wm,wb,validst,ep,n)
     rows.append(dict(panel=panel,source=sid,kind=kind,t=ti,checkpoint_sha256=h.hexdigest(),physical_loss=float(loss.detach()),decoder_gradient_norm=float(g0.norm()),noisy_input_vjp_norm=float(gk.norm()),decoder_vs_jacobian_direction_cosine=cos,jvp_finite_difference_relative_error=ferr,latent_step_rms=float(med_step.square().mean().sqrt()),base_stick_speed=base_metrics['base'][0],direct_stick_speed=base_metrics['direct'][0],jacobian_stick_speed=base_metrics['denoiser_jacobian'][0],base_root_speed=base_metrics['base'][1],direct_root_speed=base_metrics['direct'][1],jacobian_root_speed=base_metrics['denoiser_jacobian'][1],base_root_path=base_metrics['base'][2],direct_root_path=base_metrics['direct'][2],jacobian_root_path=base_metrics['denoiser_jacobian'][2],direct_body_pos_delta=md['world_pos_rmse_all'],jacobian_body_pos_delta=mm['world_pos_rmse_all'],direct_body_vel_delta=md['world_vel_rmse_h_all'],jacobian_body_vel_delta=mm['world_vel_rmse_h_all'],direct_root_relative_joint_vel_delta=md['root_relative_joint_vel_rmse_h'],jacobian_root_relative_joint_vel_delta=mm['root_relative_joint_vel_rmse_h'],direct_outside_interval_excursion=md['outside_interval_max_excursion_m'],jacobian_outside_interval_excursion=mm['outside_interval_max_excursion_m']))
   print('done',panel,sid,flush=True)
 out=ROOT/'research/first-principles-denoiser-recovery/results/stage5_jvp.csv'
 with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print(out)
if __name__=='__main__':main()
