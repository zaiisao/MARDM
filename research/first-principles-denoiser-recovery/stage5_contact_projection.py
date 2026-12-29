#!/usr/bin/env python3
"""Matched localized STICK-to-SLIDE response on update-0 and update-100 checkpoints."""
import csv,hashlib,pathlib,sys
import numpy as np,torch
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'research/first-principles-ae-recovery'))
from stage3_ae_recovery import select_archived,get_geometry,support_points_world,prescribed_support_velocity

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 from models.AE import AE_models
 from models.MARDM import MARDM_models
 from models.foot_contact import ContactModel
 from utils.motion_process import recover_from_ric
 pths={'C0':'/disk2/janine/mardm_diffgen_physics_100/C/step_0000.pt','A100':'/disk2/janine/mardm_historical_optimizer_recovery_2k/A_reconstruction/step_0100.pt','B100':'/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_0100.pt','C100':'/disk2/janine/mardm_diffgen_physics_100/C/step_0100.pt','A2000':'/disk2/janine/mardm_historical_optimizer_recovery_2k/A_reconstruction/step_2000.pt','B2000':'/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt'}
 dev=torch.device('cuda:1');torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
 inp='/disk2/janine/physmard_ae_recovery/input';q=np.load(pathlib.Path(inp)/'recorded_panel_64.npz');ric=q['ric'];lens=q['lengths'];ids=q['motion_ids'];o=np.load(pathlib.Path(inp)/'obs_recorded.npz');states=o['states_ind'];sel=select_archived(ids,lens,states);sid,(i,ep)=next(iter(sel.items()));n=int(lens[i]);st=states[i:i+1].astype(np.int64);stvalid=st[0,:,:n];
 from models.foot_contact.likelihood import ObservationLikelihood
 from stage3_ae_recovery import SCALES,inv_softplus
 # Mean geometry from production file; AE stats from the same archived panel inputs.
 mean=np.load(pathlib.Path(inp)/'Mean.npy').astype('float32');std=np.load(pathlib.Path(inp)/'Std.npy').astype('float32');mean_t=torch.tensor(mean,device=dev);std_t=torch.tensor(std,device=dev);geom_np=get_geometry();geom=torch.tensor(geom_np.reshape(1,12),device=dev)
 ae=AE_models['AE_Model'](input_width=67).to(dev).eval();ac=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar',map_location=dev,weights_only=False);ae.load_state_dict(ac['ae']);ae.requires_grad_(False)
 x=torch.tensor(((ric[i:i+1]-mean)/std),device=dev);x[:,n:]=0
 with torch.no_grad():z=ae.encode(x).transpose(1,2)
 from models.MARDM import MARDM
 # Build once; retain the real frozen text encoder and architecture.
 post=ContactModel();m=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',temporal_stride=4,contact_model=post).to(dev).eval();m.requires_grad_(False)
 import clip
 capfile=pathlib.Path('/disk1/jaehoon/motion-diffusion-model-dataset/HumanML3D/texts')/((ids[i].decode() if isinstance(ids[i],bytes) else str(ids[i]))+'.txt');cap=next(line.split('#')[0].strip() for line in capfile.read_text().splitlines() if line.strip());text=m.encode_text([cap])
 idx=torch.arange(ep[0]//4,(ep[0]+6)//4+1,device=dev).clamp(max=z.shape[1]-1).unique();keep=torch.ones(z.shape[1],dtype=torch.bool,device=dev);keep[idx]=False;ctx=m.forward(torch.where(keep[None,:,None],z,m.mask_latent.expand_as(z)),text,torch.zeros((1,z.shape[1]),dtype=torch.bool,device=dev))[0,idx]
 t=torch.full((len(idx),),12,dtype=torch.long,device=dev);gen=torch.Generator(device=dev).manual_seed(3407);eps=torch.randn((len(idx),512),generator=gen,device=dev);xt=m.DiffMLPs.train_diffusion.q_sample(z[0,idx],t,eps)
 stalt=st.copy();side=ep[1]
 for f in range(ep[0],ep[0]+7):
  v=int(stalt[0,side,f]);stalt[0,side,f]=v+1 if v in (1,3,5) else v
 rows=[];
 for label,path in pths.items():
  ck=torch.load(path,map_location='cpu',weights_only=False,mmap=True);h=sha(path);m.load_state_dict(ck['mardm'],strict=False);del ck
  norm=float(m.DiffMLPs.net.physical_embed.weight.norm());c0=m.contact_condition(geom,torch.tensor(st,device=dev),z.shape[1])[0,idx];c1=m.contact_condition(geom,torch.tensor(stalt,device=dev),z.shape[1])[0,idx]
  with torch.no_grad():p0=m.DiffMLPs.train_diffusion.p_mean_variance(m.DiffMLPs.net,xt,t,clip_denoised=False,model_kwargs={'c':ctx,'physical_condition':c0})['pred_xstart'];p1=m.DiffMLPs.train_diffusion.p_mean_variance(m.DiffMLPs.net,xt,t,clip_denoised=False,model_kwargs={'c':ctx,'physical_condition':c1})['pred_xstart']
  zz=z.clone();zz[0,idx]=p0;w0=recover_from_ric(ae.decode(zz.transpose(1,2))*std_t+mean_t,22)[0,:n].cpu().numpy();zz[0,idx]=p1;w1=recover_from_ric(ae.decode(zz.transpose(1,2))*std_t+mean_t,22)[0,:n].cpu().numpy()
  def metrics(w,ss):
   pts,_,_=support_points_world(w,geom_np,n);sv=prescribed_support_velocity(pts,ss[0,:,:n],n);edge=np.arange(ep[0],ep[0]+6);tv=sv[side,edge][:,[0,2]];rv=np.diff(w[:,0][:,[0,2]],axis=0)[edge]*20;opp=sv[1-side,edge][:,[0,2]];return tv,rv,opp
  v0,r0,o0=metrics(w0,st);v1,r1,o1=metrics(w1,stalt)
  rows.append(dict(checkpoint=label,path=path,sha256=h,source=sid,caption=cap,update=int(label[1:]) if label!='C0' else 0,physical_embed_norm=norm,target_support_speed_original=float(np.linalg.norm(v0,axis=-1).mean()),target_support_speed_changed=float(np.linalg.norm(v1,axis=-1).mean()),target_support_speed_delta=float(np.linalg.norm(v1,axis=-1).mean()-np.linalg.norm(v0,axis=-1).mean()),target_support_delta_rms=float(np.sqrt(np.mean(np.sum((v1-v0)**2,axis=-1)))),root_velocity_delta_rms=float(np.sqrt(np.mean(np.sum((r1-r0)**2,axis=-1)))),opposite_support_delta_rms=float(np.sqrt(np.mean(np.sum((o1-o0)**2,axis=-1)))),predicted_latent_delta_rms=float(torch.sqrt((p1-p0).square().mean())),contact_flip='STICK_to_SLIDE_same_region'))
  print(label,norm,flush=True)
 out=ROOT/'research/first-principles-denoiser-recovery/results/stage5_contact_projection.csv'
 with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print(out)
if __name__=='__main__':main()
