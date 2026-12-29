#!/usr/bin/env python3
"""Frozen-AE clean-reference latent/position/velocity/physics factorial diagnostic."""
import argparse,csv,hashlib,json,pathlib,sys,time
import numpy as np
import torch
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'research/first-principles-ae-recovery'))
from stage3_ae_recovery import C,VAR,episodes,select_archived,make_corruption,get_geometry,make_likelihood,viterbi_plans,motion_metrics,support_points_world

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<22),b''):h.update(b)
 return h.hexdigest()
def write(path,rows):
 if rows:
  path.parent.mkdir(parents=True,exist_ok=True)
  with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def root_relative_metrics(w,ref,states,episode,n):
 points=support_points_world(w,get_geometry(),n)[0];base=support_points_world(ref,get_geometry(),n)[0]
 sup=np.stack([points[f,np.arange(n),np.where(states[f,:n]>=5,2,1)] for f in range(2)])
 refsup=np.stack([base[f,np.arange(n),np.where(states[f,:n]>=5,2,1)] for f in range(2)])
 root=np.diff(w[:n,0],axis=0)*20.;root0=np.diff(ref[:n,0],axis=0)*20.
 rel=np.diff(sup-w[:n,0][None],axis=1)*20.;rel0=np.diff(refsup-ref[:n,0][None],axis=1)*20.
 start,side=episode;edges=np.arange(start,start+6)
 rmse=lambda x:float(np.sqrt(np.mean(np.square(x))))
 return {'target_root_velocity_rmse_h_m_s':rmse((root-root0)[edges][:,[0,2]]),
         'target_relative_foot_velocity_rmse_m_s':rmse((rel-rel0)[side,edges]),
         'target_world_support_velocity_rmse_m_s':rmse((np.diff(sup,axis=1)-np.diff(refsup,axis=1))[side,edges]*20.)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--panel',choices=['archived','diagnostic','both'],default='both');p.add_argument('--sources',type=int,default=0);p.add_argument('--device',default='cuda:0');p.add_argument('--input-dir',default='/disk2/janine/physmard_ae_recovery/input');p.add_argument('--ae',default='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar');p.add_argument('--out',default='/disk2/janine/frozen_trajectory_likelihood/stage4');p.add_argument('--steps',type=int,default=100);p.add_argument('--sigma-pos',type=float,default=.010);a=p.parse_args()
 torch.set_num_threads(4);dev=torch.device(a.device);torch.cuda.set_device(dev);torch.cuda.reset_peak_memory_stats(dev);started=time.perf_counter()
 from models.AE import AE_models
 from models.physical_likelihood import physical_nll
 from utils.motion_process import recover_from_ric
 inp=pathlib.Path(a.input_dir)
 with np.load(inp/'recorded_panel_64.npz',allow_pickle=False) as q:ric=q['ric'];lens=q['lengths'];ids=q['motion_ids']
 with np.load(inp/'obs_recorded.npz',allow_pickle=False) as q:obs={k:q[k] for k in q.files}
 assert np.array_equal(ids,obs['motion_ids']) and np.array_equal(lens,obs['lengths'])
 mean=np.load(inp/'Mean.npy').astype('float32');std=np.load(inp/'Std.npy').astype('float32');mean_t=torch.as_tensor(mean,device=dev);std_t=torch.as_tensor(std,device=dev)
 ae=AE_models['AE_Model'](input_width=67).to(dev).eval();ck=torch.load(a.ae,map_location='cpu',weights_only=False);ae.load_state_dict(ck['ae'],strict=True);del ck;ae.requires_grad_(False)
 geom_np=get_geometry();like=make_likelihood(dev);panels=[]
 diag=viterbi_plans(ric,lens,geom_np,None,None,dev)
 if a.panel in ('archived','both'):panels.append(('archived',obs['states_ind'],select_archived(ids,lens,obs['states_ind'])))
 if a.panel in ('diagnostic','both'):panels.append(('diagnostic',diag,select_archived(ids,lens,diag)))
 rows=[];case_list=[('clean',0)]+[(k,s) for k in ('foot_drift','root_drift','foot_jitter','root_jitter') for s in (-1,1)]
 for pname,states_all,selected in panels:
  selected=list(selected.items())
  if a.sources:selected=selected[:a.sources]
  idx=np.array([v[0] for _,v in selected]);B=len(idx);length=np.asarray(lens[idx],np.int64);states=states_all[idx].astype(np.int64);eps=[v[1] for _,v in selected];clean=ric[idx].copy()
  xt=torch.as_tensor(clean,device=dev,dtype=torch.float32);norm=(xt-mean_t)/std_t;norm[torch.arange(196,device=dev)[None,:]>=torch.as_tensor(length,device=dev)[:,None]]=0
  with torch.no_grad():zstar=ae.encode(norm)
  valid_tok=torch.arange(zstar.shape[-1],device=dev)[None,:]<(torch.as_tensor(length,device=dev)[:,None]+3)//4
  # Match the existing Stage 4 latent-proximity scale: per-channel clean-latent SD, floored at 1e-3.
  zscale=zstar.std(dim=(0,2),keepdim=True).clamp_min(1e-3)
  geom=torch.as_tensor(np.repeat(geom_np[None],B,axis=0),device=dev,dtype=torch.float32)
  clean_world=recover_from_ric(xt,22)
  for kind,sign in case_list:
   corrupt=clean.copy()
   if kind!='clean':
    for j,ep in enumerate(eps):corrupt[j,:length[j]],_=make_corruption(clean[j,:length[j]],int(length[j]),states[j,:,:length[j]],ep[1],ep,kind,sign)
   xn=torch.as_tensor(corrupt,device=dev,dtype=torch.float32);xn=(xn-mean_t)/std_t;xn[torch.arange(196,device=dev)[None,:]>=torch.as_tensor(length,device=dev)[:,None]]=0
   with torch.no_grad():z0=ae.encode(xn)
   # All eight arms share the same clean-latent reference and corrupted initialization.
   for arm,add_pos,add_vel,add_phys in [('A0',0,0,0),('A1',0,0,1),('B0',0,1,0),('B1',0,1,1),('C0',1,0,0),('C1',1,0,1),('D0',1,1,0),('D1',1,1,1)]:
    delta=torch.nn.Parameter(torch.zeros_like(z0));opt=torch.optim.Adam([delta],lr=.01)
    for step in range(a.steps+1):
     z=z0+delta;decoded_n=ae.decode(z);decoded=decoded_n*std_t+mean_t;pred_world=recover_from_ric(decoded.float(),22)
     valid=torch.arange(196,device=dev)[None,:]<torch.as_tensor(length,device=dev)[:,None]
     edge=valid[:,:-1]&valid[:,1:]
     dpos=pred_world-clean_world
     dvel=(pred_world[:,1:]-pred_world[:,:-1])-(clean_world[:,1:]-clean_world[:,:-1])
     l_lat=.5*(((z-zstar)/zscale).square()*valid_tok[:,None,:]).sum()/B
     l_pos=.5*(dpos.square()*valid[:,:,None,None]).sum()/B/(a.sigma_pos**2)
     l_vel=.5*(dvel.square()*edge[:,:,None,None]).sum()/B/(6.498516929237361e-6)
     parts=physical_nll(decoded_n,torch.as_tensor(length,device=dev),mean_t,std_t,geom,torch.as_tensor(states,device=dev),like,torch.full((B,),VAR,device=dev),C)
     l_phys=sum(parts.values())
     total=l_lat+add_pos*l_pos+add_vel*l_vel+add_phys*l_phys
     if step in (0,1,2,5,10,20,40,60,80,100):
      ww=pred_world.detach().cpu().numpy();cw=clean_world.detach().cpu().numpy()
      for j,((sid,_),(st,ep)) in enumerate(zip(selected,zip(states,eps))):
       n=int(length[j]);met=motion_metrics(ww[j],cw[j],st[:,:n],ep,n)
       # Correct the legacy Stage 4 helper's missing 20 Hz factor for this report.
       d=ww[j,:n]-cw[j,:n];rv=np.diff(d-d[:,0:1],axis=0)*20.;met['root_relative_joint_vel_rmse_h']=float(np.sqrt(np.mean(rv[:,:,:][:,:,[0,2]]**2)))
       kin=root_relative_metrics(ww[j],cw[j],st,ep,n)
       row={'panel':pname,'source':sid,'input_row':int(idx[j]),'kind':kind,'sign':sign,'arm':arm,'step':step,'target_episode_start':ep[0],'target_side':ep[1],**kin,
        'loss_latent_clean':float(l_lat.detach()),'loss_position_quadratic':float(l_pos.detach()),'loss_velocity_quadratic':float(l_vel.detach()),'loss_physical_total':float(l_phys.detach()),
        'loss_height':float(parts['height'].detach()),'loss_pitch':float(parts['pitch'].detach()),'loss_sticking':float(parts['velocity'].detach()),'loss_penetration':float(parts['penetration'].detach()),
        'latent_delta_norm':float(delta.detach()[j].norm()),**met}
       rows.append(row)
     if step==a.steps:break
     opt.zero_grad(set_to_none=True);total.backward();opt.step()
   print('complete',pname,kind,sign,flush=True)
 out=pathlib.Path(a.out);outfile=out/f'stage4_{a.panel}_trajectory.csv';write(outfile,rows)
 meta={'panel':a.panel,'checkpoint':a.ae,'checkpoint_sha256':sha(a.ae),'mean_sha256':sha(inp/'Mean.npy'),'std_sha256':sha(inp/'Std.npy'),'recorded_panel_sha256':sha(inp/'recorded_panel_64.npz'),'contact_observations_sha256':sha(inp/'obs_recorded.npz'),'sources':{n:len(s) for n,_,s in panels},'arms':['A0','A1','B0','B1','C0','C1','D0','D1'],'steps':a.steps,'latent_reference':'clean recorded AE latent, standardized by channel SD over selected clean panel and token positions (floor 1e-3)','position_variance_m2':a.sigma_pos**2,'velocity_variance_m2_per_frame2':6.498516929237361e-6,'loss_reduction':'valid-element sums per clip, then mean over clips; physical_nll retains existing batch mean','optimizer':'Adam lr .01, temporary latent delta only; no AE parameter updates','device':torch.cuda.get_device_name(dev),'seconds':time.perf_counter()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(dev),'peak_reserved_bytes':torch.cuda.max_memory_reserved(dev),'output':str(outfile)}
 meta['position_sigma_m']=a.sigma_pos
 out.mkdir(parents=True,exist_ok=True);(out/f'stage4_{a.panel}_trajectory.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
