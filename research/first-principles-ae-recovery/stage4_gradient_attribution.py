#!/usr/bin/env python3
"""Small representative frozen-decoder physical-gradient/JVP attribution."""
import argparse,csv,pathlib
import numpy as np
import torch
from stage3_ae_recovery import (C,VAR,SCALES,FPS,episodes,select_archived,make_corruption,
    get_geometry,make_likelihood,viterbi_plans)

def main():
 p=argparse.ArgumentParser();p.add_argument('--panel',choices=['archived','diagnostic'],required=True);p.add_argument('--device',default='cuda:2');p.add_argument('--sources',type=int,default=8);p.add_argument('--input-dir',default='/disk2/janine/physmard_ae_recovery/input');p.add_argument('--out',default='/disk2/janine/physmard_ae_recovery');p.add_argument('--ae',default='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar');p.add_argument('--mean',default='/disk2/janine/physmard_ae_recovery/input/Mean.npy');p.add_argument('--std',default='/disk2/janine/physmard_ae_recovery/input/Std.npy');a=p.parse_args()
 from models.AE import AE_models
 from models.physical_likelihood import physical_nll
 from models.foot_contact.geometry import foot_measurements
 from utils.motion_process import recover_from_ric
 dev=torch.device(a.device)
 with np.load(pathlib.Path(a.input_dir)/'recorded_panel_64.npz',allow_pickle=False) as q:ric=q['ric'];lens=q['lengths'];ids=q['motion_ids']
 with np.load(pathlib.Path(a.input_dir)/'obs_recorded.npz',allow_pickle=False) as q:obs={k:q[k] for k in q.files}
 mean=torch.as_tensor(np.load(a.mean).astype('float32'),device=dev);std=torch.as_tensor(np.load(a.std).astype('float32'),device=dev)
 geom=get_geometry();diag=viterbi_plans(ric,lens,geom,None,None,dev) if a.panel=='diagnostic' else None
 states=obs['states_ind'] if a.panel=='archived' else diag;sel=select_archived(ids,lens,states)
 ae=AE_models['AE_Model'](input_width=67).to(dev);ck=torch.load(a.ae,map_location=dev,weights_only=False);ae.load_state_dict(ck['ae']);ae.eval().requires_grad_(False);like=make_likelihood(dev)
 rows=[];sources=list(sel.items())[:a.sources]
 def world(z):return recover_from_ric(ae.decode(z)*std+mean,22)
 def support(w,st):
  x=w[0];ank=x[:,[7,8]].transpose(0,1);toe=x[:,[10,11]].transpose(0,1)
  toe=toe.clone()
  for side in range(2):
   d=toe[side]-ank[side];bad=torch.linalg.vector_norm(d,dim=-1)<1e-6;good=torch.where(~bad)[0]
   if good.numel():toe[side,bad]=ank[side,bad]+d[good[0]]
  g=torch.as_tensor(geom,device=dev);points,_,_=foot_measurements(ank,toe,g);idx=torch.as_tensor(np.where(st>=5,2,1),device=dev);return torch.gather(points,2,idx[...,None,None].expand(2,len(st[0]),1,3)).squeeze(2)
 for sid,(i,ep) in sources:
  n=int(lens[i]);st=states[i,:,:n];base=ric[i].copy()
  for kind in ('foot_drift','root_drift','foot_jitter','root_jitter'):
   for sign in (-1,1):
    cor,_=make_corruption(base[:n],n,st,ep[1],ep,kind,sign);pad=np.zeros_like(base);pad[:n]=cor
    xx=torch.as_tensor((pad-np.load(a.mean)/np.load(a.std))[None],device=dev,dtype=torch.float32);xx[:,n:]=0
    with torch.no_grad():z0=ae.encode(xx)
    z=z0.detach().requires_grad_(True);decoded_n=ae.decode(z);decoded=decoded_n*std+mean
    parts=physical_nll(decoded_n,torch.tensor([n],device=dev),mean,std,torch.as_tensor(geom[None],device=dev),torch.as_tensor(states[i:i+1],device=dev),like,torch.tensor([VAR],device=dev),C)
    for comp,loss in list(parts.items())+[('full',sum(parts.values()))]:
     gz=torch.autograd.grad(loss,z,retain_graph=True)[0]
     gx=torch.autograd.grad(loss,decoded_n,retain_graph=True)[0]/std
     tangent=-gz/gz.square().mean().sqrt().clamp_min(1e-12)*.01
     w0,dw=torch.autograd.functional.jvp(world,(z,),(tangent,),create_graph=False,strict=False)
     # Fixed 0.01 latent RMS step keeps directions comparable without forcing
     # a large decoder-nullspace direction to produce an arbitrary 1 cm move.
     # Numerical finite difference check for the first component/source only.
     fd=np.nan;fd_small=np.nan;fd_series='';fd_native_series=''
     if sid==sources[0][0] and kind=='foot_drift' and sign==1 and comp=='velocity':
      errs=[]
      x0,dx=torch.autograd.functional.jvp(lambda q:ae.decode(q)*std+mean,(z,),(tangent,),create_graph=False,strict=False);errs_native=[]
      with torch.no_grad():
       for eps in (1.,3e-1,1e-1,3e-2,1e-2):
        w1=world(z+eps*tangent);errs.append(float((torch.linalg.vector_norm((w1-w0-eps*dw)[:,:n])/torch.linalg.vector_norm(eps*dw[:,:n]).clamp_min(1e-12)).item()))
        x1=ae.decode(z+eps*tangent)*std+mean;errs_native.append(float((torch.linalg.vector_norm(x1-x0-eps*dx)/torch.linalg.vector_norm(eps*dx).clamp_min(1e-12)).item()))
      fd,fd_small=min(errs),errs[-1];fd_series=';'.join(f'{v:.6g}' for v in errs)
      fd_native_series=';'.join(f'{v:.6g}' for v in errs_native)
     dz=dw[0,:n];root=dz[:,0];target=dz[:,[7,10] if ep[1]==0 else [8,11]];other=dz[:,[8,11] if ep[1]==0 else [7,10]];upper=dz[:,13:]
     _,dsup=torch.autograd.functional.jvp(lambda q:support(q,states[i]),(w0,),(dw,),create_graph=False,strict=False)
     native=decoded;direct_tangent=-gx
     wdirect,direct_dw=torch.autograd.functional.jvp(lambda q:recover_from_ric(q,22),(native,),(direct_tangent,),create_graph=False,strict=False)
     dscale=torch.sqrt((dw[0,:n]**2).sum(-1).mean())/torch.sqrt((direct_dw[0,:n]**2).sum(-1).mean()).clamp_min(1e-12);direct_dw=direct_dw*dscale
     _,direct_dsup=torch.autograd.functional.jvp(lambda q:support(q,states[i]),(wdirect,),(direct_dw,),create_graph=False,strict=False)
     target_edges=torch.arange(ep[0],ep[0]+6,device=dev);drootv=torch.diff(dw[0,:n,0][:,[0,2]],dim=0)*FPS;dsupv=torch.diff(dsup[ep[1],:n][:,[0,2]],dim=0)*FPS;drelv=dsupv[target_edges]-drootv[target_edges]
     inp_world=recover_from_ric(torch.as_tensor(pad[None],device=dev),22);clean_world=recover_from_ric(torch.as_tensor(base[None],device=dev),22);sc=support(inp_world,states[i]);s0=support(clean_world,states[i]);inp_err=torch.diff(sc[ep[1],:n][:,[0,2]]-s0[ep[1],:n][:,[0,2]],dim=0)*FPS;inp_err=inp_err[target_edges];den=torch.linalg.vector_norm(inp_err,dim=-1).clamp_min(1e-12);projroot=((drootv[target_edges]*inp_err).sum(-1)/den).mean();projrel=((drelv*inp_err).sum(-1)/den).mean()
     direct_root=direct_dw[0,:n,0];direct_rootv=torch.diff(direct_root[:,[0,2]],dim=0)*FPS;direct_support_delta=torch.diff(direct_dsup[ep[1],:n][:,[0,2]],dim=0)*FPS;direct_relv=direct_support_delta[target_edges]-direct_rootv[target_edges]
     direct_projroot=((direct_rootv[target_edges]*inp_err).sum(-1)/den).mean();direct_projrel=((direct_relv*inp_err).sum(-1)/den).mean()
     rows.append(dict(panel=a.panel,source=sid,kind=kind,sign=sign,episode_start=ep[0],target_side=ep[1],component=comp,latent_grad_norm=float(gz.norm()),latent_tangent_rms=float(tangent.square().mean().sqrt()),normalized_joint_delta_rms_m=float(torch.sqrt((dz**2).sum(-1).mean())),root_delta_rms_m=float(torch.sqrt((root**2).sum(-1).mean())),target_foot_delta_rms_m=float(torch.sqrt((target**2).sum(-1).mean())),opposite_foot_delta_rms_m=float(torch.sqrt((other**2).sum(-1).mean())),upper_body_delta_rms_m=float(torch.sqrt((upper**2).sum(-1).mean())),outside_interval_joint_delta_rms_m=float(torch.sqrt((dz[np.r_[0:max(0,ep[0]-3),min(n,ep[0]+10):n]]**2).sum(-1).mean())),episode_root_velocity_delta_rms_m_s=float(torch.sqrt((drootv[target_edges]**2).sum(-1).mean())),episode_relative_support_velocity_delta_rms_m_s=float(torch.sqrt((drelv**2).sum(-1).mean())),root_projection_onto_injected_m_s=float(projroot),relative_projection_onto_injected_m_s=float(projrel),direct_root_delta_rms_m=float(torch.sqrt((direct_root**2).sum(-1).mean())),direct_support_velocity_delta_rms_m_s=float(torch.sqrt((direct_support_delta[target_edges]**2).sum(-1).mean())),direct_relative_support_velocity_delta_rms_m_s=float(torch.sqrt((direct_relv**2).sum(-1).mean())),direct_root_projection_onto_injected_m_s=float(direct_projroot),direct_relative_projection_onto_injected_m_s=float(direct_projrel),finite_difference_relative_error=fd,finite_difference_relative_error_last=fd_small,finite_difference_error_series=fd_series,finite_difference_native_error_series=fd_native_series))
  print('completed',a.panel,sid,flush=True)
 out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
 with open(out/f'{a.panel}_gradient_attribution.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('wrote',len(rows))
if __name__=='__main__':main()
