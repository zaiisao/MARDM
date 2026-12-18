#!/usr/bin/env python3
"""Paired inference-only test of physical-likelihood transfer to generation."""
import argparse, copy, hashlib, json, math, random, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.geometry import load_support_geometry,support_point_positions,foot_frame,flat_ankle_to_toe_angle
from models.foot_contact.inference import recover_world_joints,feet_from_world_joints,sample_posterior_geometry_and_states,sample_text_geometry_and_states
from models.foot_contact.posterior import ManuscriptContactPosterior
from models.foot_contact.semantics import STICK,SLIDE,classify_contact_transitions,support_indices
from train_physmard import load_generator

PANEL=ROOT/'research/historical-physical-evaluation/dev_panel_256.json'
GMAN=ROOT/'research/verified-physmard/results/evaluation/generation_manifests/Verified_J3_EMA.json'
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
AEARR=Path('/disk4/jaehoon/physmard_verified_20261217/generated/AE_reconstruction/generated_dev_panel_256.npz')
DATA=Path('/disk4/jaehoon/HumanML3D');BASE=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')
EM=Path('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_mean.npy');ES=EM.with_name('eval_std.npy')
FPS=20.;TS=(0,4,9,19,29,39,49);SEED_STRIDE=10_000_019

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def seed_all(s):random.seed(int(s));np.random.seed(int(s)%2**32);torch.manual_seed(int(s));torch.cuda.manual_seed_all(int(s))
def select_panel(panel):
 forced={39,167};out=[]
 for cat in sorted({r['category'] for r in panel}):
  quota=10 if cat=='stationary' else 9
  pool=[r for r in panel if r['category']==cat];must=[r for r in pool if int(r['panel_index']) in forced]
  rest=[r for r in pool if int(r['panel_index']) not in forced]
  rest.sort(key=lambda r:sha_text(f"transfer-v1|{cat}|{r['motion_id']}"))
  out+=must+rest[:quota-len(must)]
 out.sort(key=lambda r:int(r['panel_index']))
 assert len(out)==64 and forced <= {int(r['panel_index']) for r in out}
 return out
def sha_text(x):return hashlib.sha256(x.encode()).hexdigest()

def scales(p):
 with torch.no_grad():return {k:float(v.detach().cpu()) for k,v in p.scales().items()}
def load_posterior(j3path,p3path,device):
 jb=torch.load(j3path,map_location='cpu',weights_only=False);s=jb['posterior'];g=load_support_geometry();sides=('left','right')
 p=ManuscriptContactPosterior(s['geometry_encoder.feature_mean'],s['geometry_encoder.feature_sd'],torch.tensor([g[x]['mean'] for x in sides]),torch.tensor([g[x]['covariance'] for x in sides]))
 p.load_state_dict(s,strict=True);p.to(device).eval().requires_grad_(False)
 pb=torch.load(p3path,map_location='cpu',weights_only=False);p0=copy.deepcopy(p);p0.load_state_dict(pb.get('state_dict',pb),strict=True)
 return p,p0,s
def model_for(variant,p0path,j3path,device):
 m=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,contact_conditioning=True,contact_attention_mode='aligned_local').to(device)
 if variant.startswith('P0'):
  load_generator(m,BASE,p0path,'ema' if variant.endswith('ema') else 'raw')
 elif variant=='J3_raw':
  jb=torch.load(j3path,map_location='cpu',weights_only=False);m.load_state_dict(jb['model'],strict=True)
 else:
  load_generator(m,BASE,p0path,'ema');jb=torch.load(j3path,map_location='cpu',weights_only=False)
  m.load_state_dict(jb['ema_trainable'],strict=False)
 return m.eval().requires_grad_(False)

def sample_conditions(rows,refs,p,txtmodel,em,es,device):
 out={}
 for r in rows:
  i=int(r['panel_index']);n=int(r['frames']);base=int(r['paired_generation_seed'])
  norm=torch.as_tensor(refs[i:i+1,:n],device=device);j=recover_world_joints(norm,torch.tensor([n],device=device),em,es)
  a,t,sides=feet_from_world_joints(j);text=txtmodel.encode_text([r['caption']])
  gen=torch.Generator(device=device).manual_seed(base+6_000_037)
  ge,st=sample_posterior_geometry_and_states(p,a.reshape(2,n,3),t.reshape(2,n,3),torch.full((2,),n,device=device,dtype=torch.long),sides,text.repeat_interleave(2,0),generator=gen)
  out[i]={'teacher_geometry':ge.reshape(1,12).detach(),'teacher_states':st.reshape(1,2,n).detach()}
  gen=torch.Generator(device=device).manual_seed(base+7_000_051)
  ge,st=sample_text_geometry_and_states(p,p.contact_prior,text,torch.tensor([n],device=device),196,generator=gen)
  out[i].update(text_geometry=ge.detach(),text_states=st[...,:196].detach())
 return out

def eval_to_train(x,em,es,tm,ts):return (x*es[None,None]+em[None,None]-tm[None,None])/ts[None,None]
def train_to_eval(x,tm,ts,em,es):return ((x*ts[None,None]+tm[None,None]-em[None,None])/es[None,None]).detach().cpu().numpy()

def stack_condition(ids,conds,name):
 ge=torch.cat([conds[i][name+'_geometry'] for i in ids],0);states=[]
 for i in ids:
  s=conds[i][name+'_states'];n=s.shape[-1]
  if n<196:s=torch.cat((s,s[...,-1:].expand(-1,-1,196-n)),dim=-1)
  states.append(s[...,:196])
 return ge,torch.cat(states,0)

def run_proxy(m,ae,rows,conds,refs,t,noise,seed,em,es,tm,ts,device,cal):
 ids=[int(r['panel_index']) for r in rows];lens=torch.tensor([int(r['frames']) for r in rows],device=device)
 x=eval_to_train(torch.as_tensor(refs[ids],device=device),em,es,tm,ts);z=ae.encode(x)
 ge,st=stack_condition(ids,conds,'teacher')
 seq=torch.full((len(rows),),int(t),device=device,dtype=torch.long)
 noise=noise[:len(rows),:z.shape[-1],:z.shape[1]];seed_all(seed)
 pred,_,_,_=m.differentiable_physics_proxy(z,[r['caption'] for r in rows],lens//4,
  decoder=lambda q:ae.decode_for_valid_lengths(q,lens//4),mean=tm,std=ts,geometry=ge,contact_states=st,
  contact_calibration={k:torch.tensor(v,device=device) for k,v in cal.items()},sequence_t=seq,noise=noise)
 return train_to_eval(pred,tm,ts,em,es)

def summary_array(x):
 x=np.asarray(x,dtype=np.float64);x=x[np.isfinite(x)]
 if not len(x):return {'n':0,'mean':None,'rms':None,'median':None,'p90':None,'p95':None,'max':None}
 return {'n':int(len(x)),'mean':float(x.mean()),'rms':float(np.sqrt(np.mean(x*x))),'median':float(np.median(x)),
  'p90':float(np.percentile(x,90)),'p95':float(np.percentile(x,95)),'max':float(x.max())}

def episode_stats(points,states,n,root,joints):
 speeds=[];disps=[];paths=[];lowsp=[];highj=[];stick_frames=np.isin(states[:,:n],(1,3,5));selected=[];classes=np.full((2,n),-1,np.int8)
 for f in range(2):
  row=states[f,:n];idx=support_indices(torch.as_tensor(row)).numpy();xyz=np.stack([points[f,t,idx[t]] for t in range(n)])
  vel=np.zeros((n,2));vel[1:]=np.diff(xyz[:,(0,2)],axis=0)*FPS;sp=np.linalg.norm(vel,axis=-1)
  persist=np.zeros(n,bool)
  if n>1:classes[f,1:]=classify_contact_transitions(torch.as_tensor(row[:-1]),torch.as_tensor(row[1:])).numpy();persist[1:]=classes[f,1:]==STICK
  speeds.extend(sp[persist]*100.);selected.append((xyz,sp,persist))
  t=1
  while t<n:
   if not persist[t]:t+=1;continue
   a=t-1
   while t<n and persist[t]:t+=1
   b=t-1;coords=xyz[a:b+1][:,(0,2)]
   if len(coords)>1:paths.append(np.linalg.norm(np.diff(coords,axis=0),axis=-1).sum()*100);disps.append(np.linalg.norm(coords[-1]-coords[0])*100)
  kernel=np.ones(5)/5;low=np.stack([np.convolve(xyz[:,k],kernel,mode='same') for k in (0,2)],-1)
  lv=np.zeros_like(low);lv[1:]=np.diff(low,axis=0)*FPS;hi=xyz[:,(0,2)]-low
  lowsp.extend(np.linalg.norm(lv,axis=-1)[persist]);highj.extend(np.linalg.norm(hi,axis=-1)[persist])
 # Historical root-foot cancellation on geometrically near-floor selected supports.
 rv=np.diff(root[:,(0,2)],axis=0)*FPS;relative=joints-joints[:,0:1];relv=np.diff(relative,axis=0)*FPS
 # Match the historical formula using ankle-center foot velocities and root-relative velocities.
 ankles=joints[:,[7,8]][:,:,(0,2)];av=np.diff(ankles,axis=0)*FPS;rootb=rv[:,None,:];relfoot=av-rootb
 den=np.linalg.norm(rootb,axis=-1)+np.linalg.norm(relfoot,axis=-1);cancel=1-np.linalg.norm(av,axis=-1)/np.maximum(den,1e-8)
 valid=(np.abs(joints[:-1,[7,8],1])<=.06)&(joints[:-1,[7,8],1]>=-.06)
 return classes,{'sticking_speed_cm_s':summary_array(speeds),'sticking_exceedance_fraction':{str(k):float(np.mean(np.asarray(speeds)>k)) if speeds else None for k in (2,5,10,20)},
  'sticking_path_cm':float(np.sum(paths)) if paths else 0.,'sticking_episode_net_displacement_cm':summary_array(disps),
  'low_frequency_foot_drift_cm_s':float(np.mean(lowsp)*100) if lowsp else 0.,'high_frequency_foot_jitter_cm':float(np.sqrt(np.mean(np.square(highj)))*100) if highj else 0.,
  'root_mean_speed_m_s':float(np.linalg.norm(rv,axis=-1).mean()) if len(rv) else 0.,'root_path_length_m':float(np.linalg.norm(rv,axis=-1).sum()/FPS) if len(rv) else 0.,
  'root_net_displacement_m':float(np.linalg.norm(root[-1]-root[0])) if len(root)>1 else 0.,
  'root_relative_joint_amplitude_rms_m':float(np.sqrt(np.mean(relative**2))),
  'root_relative_joint_velocity_rms_m_s':float(np.sqrt(np.mean(relv**2))) if relv.size else 0.,
  'root_foot_cancellation':float(cancel[valid].mean()) if valid.any() else None},stick_frames

def evaluate_batch(m,norm_eval,lens,geometry,states,cal,em,es,tm,ts,device):
 from utils.motion_process import recover_from_ric
 b,f=norm_eval.shape[:2];lens=torch.as_tensor(lens,device=device,dtype=torch.long);ge=torch.as_tensor(geometry,device=device,dtype=torch.float32).reshape(b,2,6);st=torch.as_tensor(states,device=device,dtype=torch.long)[:,:,:f]
 train=eval_to_train(torch.as_tensor(norm_eval,device=device),em,es,tm,ts)
 cal_t={k:torch.tensor(v,device=device) for k,v in cal.items()}
 nll,prod=m.physics_nll(train,frame_lengths=lens,mean=tm,std=ts,sequence_t=torch.zeros(b,device=device,dtype=torch.long),geometry=ge,contact_states=st,
  contact_calibration=cal_t)
 physical=torch.as_tensor(norm_eval,device=device)*es[None,None]+em[None,None];j=recover_from_ric(physical,22)
 for i,n in enumerate(lens.tolist()):
  if n<f:j[i,n:]=j[i,n-1:n]
 a=torch.stack((j[:,:,7],j[:,:,8]),1);toe=torch.stack((j[:,:,10],j[:,:,11]),1);valid=torch.arange(f,device=device)[None,None,:]<lens[:,None,None]
 a=torch.where(valid[...,None],a,torch.zeros_like(a));u=torch.zeros_like(a);u[...,0]=1;toe=torch.where(valid[...,None],toe,a+u)
 pts=support_point_positions(a.reshape(b*2,f,3),toe.reshape(b*2,f,3),ge.reshape(b*2,6)).reshape(b,2,f,3,3);idx=support_indices(st)
 chosen=pts.gather(3,idx[...,None,None].expand(-1,-1,-1,1,3)).squeeze(3);height=chosen[...,1]
 _,_,_,pitch=foot_frame(a.reshape(b*2,f,3),toe.reshape(b*2,f,3));pitch=pitch.reshape(b,2,f);flat=flat_ankle_to_toe_angle(ge.reshape(b*2,6)).reshape(b,2)
 sc={k:torch.as_tensor(v,device=device,dtype=torch.float32) for k,v in cal.items()};air=st==0;hm=torch.where(air,sc['air_height_mean'],torch.zeros_like(height));hs=torch.where(air,sc['air_height_sd'],sc['contact_height_sd']);hz=(height-hm)/hs;hnll=.5*hz.square()+hs.log()+.5*math.log(2*math.pi)
 fm=(st==1)|(st==2);pm=torch.where(fm,flat[:,:,None],sc['other_pitch_mean']);ps=torch.where(fm,sc['flat_pitch_sd'],sc['other_pitch_sd']);pz=(pitch-pm)/ps;pnll=.5*pz.square()+ps.log()+.5*math.log(2*math.pi)
 vel=torch.zeros((b,2,f,2),device=device);speed=torch.zeros((b,2,f),device=device);vquad=torch.zeros_like(speed);vnll=torch.zeros_like(speed);classes=torch.full((b,2,f),-1,device=device,dtype=torch.long)
 if f>1:
  ci=support_indices(st[:,:,1:]);cur=pts[:,:,1:].gather(3,ci[...,None,None].expand(-1,-1,-1,1,3)).squeeze(3);prev=pts[:,:,:-1].gather(3,ci[...,None,None].expand(-1,-1,-1,1,3)).squeeze(3)
  v=(cur[...,(0,2)]-prev[...,(0,2)])*FPS;cl=classify_contact_transitions(st[:,:,:-1],st[:,:,1:]);classes[:,:,1:]=cl
  sd=torch.where(cl==STICK,sc['stick_speed_sd'],torch.where(cl==SLIDE,sc['slide_speed_sd'],sc['free_speed_sd']));z2=(v/sd[...,None]).square();step=torch.arange(1,f,device=device)[None,None,:]<lens[:,None,None]
  vel[:,:,1:]=v*step[...,None];speed[:,:,1:]=torch.linalg.vector_norm(v,dim=-1)*100*step;vquad[:,:,1:]=z2.sum(-1)*step;vnll[:,:,1:]=(.5*z2+sd[...,None].log()+.5*math.log(2*math.pi)).sum(-1)*step
 mask=valid.float();hq=(hz.square()*mask).sum((1,2));pq=(pz.square()*mask).sum((1,2));vq=vquad.sum((1,2));hn=(hnll*mask).sum((1,2));pn=(pnll*mask).sum((1,2));vn=vnll.sum((1,2))
 production=m.contact_sticking_residual(j,ge,st,lens,contact_calibration=cal_t,return_terms=True)
 actual=production['height_nll']+production['pitch_nll']+production['velocity_nll']
 if not torch.allclose(actual,hn+pn+vn,atol=2e-3,rtol=2e-5):raise RuntimeError('frame sums disagree with production contact_sticking_residual')
 if not torch.allclose(nll,actual.mean(),atol=2e-3,rtol=2e-5):raise RuntimeError('physics_nll differs from sequence likelihood sums')
 if not torch.allclose(production['height'],hq,atol=2e-3,rtol=2e-5) or not torch.allclose(production['pitch'],pq,atol=2e-3,rtol=2e-5) or not torch.allclose(production['velocity'],vq,atol=2e-3,rtol=2e-5):raise RuntimeError('frame quadratic terms differ from production residual sums')
 rows=[]
 for i,n in enumerate(lens.tolist()):
  root=j[i,:n,0][:,(0,2)].detach().cpu().numpy();jn=j[i,:n].detach().cpu().numpy();pt=pts[i,:,:n].detach().cpu().numpy();state_np=st[i,:,:n].detach().cpu().numpy()
  cls_np=classes[i,:,:n].detach().cpu().numpy().astype('int8');spd=speed[i,:,:n].detach().cpu().numpy();stick=(cls_np==STICK);spvals=spd[stick]
  transition_classes,motion,stick_frames=episode_stats(pt,state_np,n,root,jn)
  nh=2*n;nv=2*max(0,n-1)
  frame={'height_m':height[i,:,:n].detach().cpu().numpy().astype('float32'),'height_z':hz[i,:,:n].detach().cpu().numpy().astype('float32'),
   'height_nll':hnll[i,:,:n].detach().cpu().numpy().astype('float32'),'pitch_rad':pitch[i,:,:n].detach().cpu().numpy().astype('float32'),
   'pitch_residual_rad':(pitch-pm)[i,:,:n].detach().cpu().numpy().astype('float32'),'pitch_z':pz[i,:,:n].detach().cpu().numpy().astype('float32'),
   'pitch_nll':pnll[i,:,:n].detach().cpu().numpy().astype('float32'),'velocity_xz_m_s':vel[i,:,:n].detach().cpu().numpy().astype('float32'),
   'velocity_speed_cm_s':spd.astype('float32'),'velocity_z2':vquad[i,:,:n].detach().cpu().numpy().astype('float32'),
   'velocity_nll':vnll[i,:,:n].detach().cpu().numpy().astype('float32'),'transition_class':cls_np,'contact_state':state_np.astype('int8'),
   'valid_frame':np.ones((2,n),dtype=bool),'valid_velocity':np.broadcast_to((np.arange(n)>0)[None],(2,n)).copy(),
   'support_point_xz':pt[:,:,:,(0,2)].astype('float32')}
  stats={'n_valid_frames':n,'n_valid_height_pitch_observations':nh,'n_valid_velocity_observations':nv,'n_persistent_sticking_edges':int(stick.sum()),
   'nll_sequence_sum_nats':{'height':float(hn[i]),'pitch':float(pn[i]),'velocity':float(vn[i]),'total':float(hn[i]+pn[i]+vn[i])},
   'quadratic_residual_energy_sequence_sum':{'height':float(hq[i]),'pitch':float(pq[i]),'velocity':float(vq[i]),'total':float(hq[i]+pq[i]+vq[i])},
   'nll_per_valid_observation_nats':{'height':float(hn[i]/max(nh,1)),'pitch':float(pn[i]/max(nh,1)),'velocity':float(vn[i]/max(nv,1)),'total':float((hn[i]+pn[i]+vn[i])/max(nh+nv,1))},
   'quadratic_per_valid_observation':{'height':float(hq[i]/max(nh,1)),'pitch':float(pq[i]/max(nh,1)),'velocity':float(vq[i]/max(nv,1))},
   'production_physics_nll_nats':float(actual[i]),'production_quadratic_energy':{'height':float(production['height'][i]),'pitch':float(production['pitch'][i]),'velocity':float(production['velocity'][i])},
   'sticking_speed_cm_s':summary_array(spvals),'sticking_speed_exceedance_fraction':{str(k):float(np.mean(spvals>k)) if len(spvals) else None for k in (2,5,10,20)},
   'sticking_cumulative_path_cm':float(motion['sticking_path_cm']),'sticking_episode_net_displacement_cm':motion['sticking_episode_net_displacement_cm'],
   'sticking_support_height_mm':summary_array((frame['height_m']*1000)[stick_frames]),'sticking_pitch_residual_rad':summary_array(frame['pitch_residual_rad'][stick_frames]),**motion}
  rows.append((stats,frame))
 return rows

def episode_stats(points,states,n,root,joints):
 sticks=[];disp=[];path=[];lf=[];hf=[];selected=[];classes=np.full((2,n),-1,np.int8)
 for foot in range(2):
  s=states[foot,:n];ids=support_indices(torch.as_tensor(s)).numpy();xyz=np.stack([points[foot,t,ids[t]] for t in range(n)])
  v=np.zeros((n,2));v[1:]=np.diff(xyz[:,(0,2)],axis=0)*FPS;sp=np.linalg.norm(v,axis=-1);persist=np.zeros(n,bool)
  if n>1:classes[foot,1:]=classify_contact_transitions(torch.as_tensor(s[:-1]),torch.as_tensor(s[1:])).numpy();persist[1:]=classes[foot,1:]==STICK
  sticks.extend(sp[persist]*100.);selected.append((xyz,sp,persist));q=1
  while q<n:
   if not persist[q]:q+=1;continue
   a=q-1
   while q<n and persist[q]:q+=1
   coords=xyz[a:q][:,(0,2)]
   if len(coords)>1:path.append(float(np.linalg.norm(np.diff(coords,axis=0),axis=-1).sum()*100));disp.append(float(np.linalg.norm(coords[-1]-coords[0])*100))
  kernel=np.ones(5)/5;low=np.stack([np.convolve(xyz[:,k],kernel,'same') for k in (0,2)],-1);lv=np.zeros_like(low);lv[1:]=np.diff(low,axis=0)*FPS;high=xyz[:,(0,2)]-low
  lf.extend(np.linalg.norm(lv,axis=-1)[persist]);hf.extend(np.linalg.norm(high,axis=-1)[persist])
 # Root-foot cancellation follows the historical geometric near-floor formula.
 rv=np.diff(root,axis=0)*FPS;ankles=joints[:,[7,8]][:,:,(0,2)];av=np.diff(ankles,axis=0)*FPS
 rel=av-rv[:,None,:];den=np.linalg.norm(rv[:,None,:],axis=-1)+np.linalg.norm(rel,axis=-1);cancel=1-np.linalg.norm(av,axis=-1)/np.maximum(den,1e-8)
 h=joints[:-1,[7,8],1];near=(h>=-.06)&(h<=.06)
 relj=joints-joints[:,0:1];relv=np.diff(relj,axis=0)*FPS
 return classes,{'sticking_speed_cm_s':summary_array(sticks),'sticking_exceedance_fraction':{str(k):float(np.mean(np.asarray(sticks)>k)) if sticks else None for k in (2,5,10,20)},
  'sticking_path_cm':float(sum(path)),'sticking_episode_net_displacement_cm':summary_array(disp),
  'low_frequency_foot_drift_cm_s':float(np.mean(lf)*100) if lf else 0.,'high_frequency_foot_jitter_cm':float(np.sqrt(np.mean(np.square(hf)))*100) if hf else 0.,
  'root_mean_speed_m_s':float(np.linalg.norm(rv,axis=-1).mean()) if len(rv) else 0.,'root_path_length_m':float(np.linalg.norm(rv,axis=-1).sum()/FPS) if len(rv) else 0.,
  'root_net_displacement_m':float(np.linalg.norm(root[-1]-root[0])) if len(root)>1 else 0.,
  'root_relative_joint_amplitude_rms_m':float(np.sqrt(np.mean(relj**2))),'root_relative_joint_velocity_rms_m_s':float(np.sqrt(np.mean(relv**2))) if relv.size else 0.,
  'root_foot_cancellation':float(cancel[near].mean()) if near.any() else None},np.isin(states[:,:n],(1,3,5))

def gen_batch(m,rows,conds,cname,cfg,seed,priorities,device,ae,tm,ts,em,es):
 ids=[int(r['panel_index']) for r in rows];lens=torch.tensor([int(r['frames']) for r in rows],device=device)
 ge,st=stack_condition(ids,conds,cname);st=st[...,:4*int((lens//4).max())];seed_all(seed)
 z=m.generate([r['caption'] for r in rows],lens//4,timesteps=18,cond_scale=cfg,temperature=1.,geometry=ge,contact_states=st,initial_priorities=priorities)
 dec=m.decoder_time_major(ae.decode_for_valid_lengths(z,lens//4)).float();return train_to_eval(dec,tm,ts,em,es)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--output',default=str(ROOT/'research/physical-likelihood-transfer'));ap.add_argument('--full-frame-archive',default='/disk4/jaehoon/physmard_verified_20261217/physical_likelihood_transfer/frame_level_physical_residuals_full.npz');args=ap.parse_args();device=torch.device(args.device)
 if device.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required for the requested inference diagnostic')
 torch.cuda.set_device(device);torch.set_num_threads(4);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 panel=json.loads(PANEL.read_text())['items'];rows=select_panel(panel)
 rz=np.load(REF,allow_pickle=False);az=np.load(AEARR,allow_pickle=False)
 for k in ('lengths','captions','motion_ids','categories','panel_indices'):
  if not np.array_equal(rz[k],az[k]):raise ValueError('reference and AE panels are misaligned at '+k)
 ref=rz['normalized_motions'].astype(np.float32);ae_ref=az['normalized_motions'].astype(np.float32)
 em=torch.as_tensor(np.load(EM).astype(np.float32),device=device);es=torch.as_tensor(np.load(ES).astype(np.float32),device=device)
 tm=torch.as_tensor(np.load(DATA/'Mean.npy').astype(np.float32),device=device);ts=torch.as_tensor(np.load(DATA/'Std.npy').astype(np.float32),device=device)
 gm=json.loads(GMAN.read_text());p0path=Path(gm['generator_checkpoint']);j3path=Path(gm['j3_checkpoint']);p3path=Path(gm['corrected_p3_checkpoint']);aepath=Path(gm['autoencoder'])
 for p,h in ((p0path,gm['generator_checkpoint_sha256']),(j3path,gm['j3_checkpoint_sha256']),(p3path,gm['corrected_p3_checkpoint_sha256']),(aepath,gm['autoencoder_sha256'])):
  if sha(p)!=h:raise RuntimeError('checkpoint checksum mismatch: '+str(p))
 posterior,p0posterior,j3state=load_posterior(j3path,p3path,device);cals={'J3_common':scales(posterior),'P0_native':scales(p0posterior),'J3_native':scales(posterior)}
 models={}
 for v in ('P0_ema','P0_raw','J3_ema','J3_raw'):print('loading',v,flush=True);models[v]=model_for(v,p0path,j3path,device)
 ae=AE_models['AE_Model'](input_width=67).to(device).eval();aes=torch.load(aepath,map_location='cpu',weights_only=False);ae.load_state_dict(aes['ae'],strict=True);ae.requires_grad_(False)
 conds=sample_conditions(rows,ref,posterior,models['J3_ema'],em,es,device);print('shared conditions sampled',flush=True)
 results=[];frames=[];groups={}
 for r in rows:groups.setdefault(int(r['panel_index'])//8,[]).append(r)
 def save_eval(source,rs,norm,cond,variant,weight,slot,t,cfg):
  ids=[int(r['panel_index']) for r in rs];mf=max(int(r['frames']) for r in rs);l=[int(r['frames']) for r in rs];norm=norm[:,:mf]
  ge_t,st_t=stack_condition(ids,conds,'teacher' if cond in ('teacher','teacher_conditioned') else 'text');ge=ge_t.cpu().numpy();st=st_t.cpu().numpy()
  native='P0_native' if variant=='P0' else 'J3_native';calnames=('J3_common',native) if variant else ('J3_common','P0_native','J3_native')
  for calname in dict.fromkeys(calnames):
   evaluated=evaluate_batch(models['J3_ema'] if variant is None else models[variant+'_'+weight],norm,l,ge,st,cals[calname],em,es,tm,ts,device)
   for ii,(metric,fa) in enumerate(evaluated):
    r=rs[ii];entry={'panel_index':int(r['panel_index']),'motion_id':r['motion_id'],'category':r['category'],'seed_slot':slot,
     'condition_mode':{'teacher':'teacher_conditioned','teacher_conditioned':'teacher_conditioned','text':'text_prior'}[cond],'source':source,'generator_checkpoint':variant or 'shared','generator_weights':weight or 'shared','timestep':t,'CFG':cfg,'calibration':calname,**metric}
    results.append(entry)
    padded={}
    for fk,fv in fa.items():
     fv=np.asarray(fv);width=[(0,0)]*fv.ndim
     if fv.ndim>1:width[1]=(0,max(0,196-fv.shape[1]))
     padded[fk]=np.pad(fv,width)
    frames.append((len(results)-1,padded))
 # Shared recorded and AE sources under all calibrations, teacher-conditioned.
 for source,array in (('recorded_ground_truth',ref),('AE_reconstruction',ae_ref)):
  for gi,rs in sorted(groups.items()):save_eval(source,rs,array[[int(r['panel_index']) for r in rs]],'teacher_conditioned',None,None,'shared',None,None)
 print('reference sources evaluated',flush=True)
 # Actual B proxy with the production all-valid-token mask and PIDM two-call DDIM estimator.
 for gi,rs0 in sorted(groups.items()):
  rs=sorted(rs0,key=lambda r:len(r['tokens'])+2,reverse=True);ids=[int(r['panel_index']) for r in rs];ml=49
  for slot in range(2):
   seed=int(panel[gi*8]['paired_generation_seed'])+slot*SEED_STRIDE;gen=torch.Generator(device=device).manual_seed(seed+41_017);noise=torch.randn((len(rs),ml,512),generator=gen,device=device)
   for t in TS:
    for v in ('P0_ema','J3_ema','P0_raw','J3_raw'):
     pred=run_proxy(models[v],ae,rs,conds,ref,t,noise,seed+53_001,em,es,tm,ts,device,cals['J3_common'])
     save_eval('training_two_call_DDIM',rs,pred,'teacher_conditioned',v.split('_')[0],v.split('_')[1],slot,t,None)
   print('training proxy group',gi,'seed',slot,'complete',flush=True)
 # Full generation. The same geometry, states, MAR priorities and initial RNG are paired.
 for gi,rs0 in sorted(groups.items()):
  rs=sorted(rs0,key=lambda r:len(r['tokens'])+2,reverse=True);ids=[int(r['panel_index']) for r in rs];ml=max(int(r['frames']) for r in rs)//4
  for slot in range(2):
   seed=int(panel[gi*8]['paired_generation_seed'])+slot*SEED_STRIDE;gp=torch.Generator(device=device).manual_seed(seed+88_013);priority=torch.rand((len(rs),ml),generator=gp,device=device)
   for cond in ('teacher','text'):
    for cfg in (1.,4.5):
     for variant in ('P0_ema','J3_ema'):
      pred=gen_batch(models[variant],rs,conds,cond,cfg,seed,priority,device,ae,tm,ts,em,es)
      save_eval('full_MAR_generation',rs,pred,cond,variant.split('_')[0],'ema',slot,None,cfg)
   print('generation group',gi,'seed',slot,'complete',flush=True)
 write_results(rows,results,frames,out,gm,p0path,j3path,p3path,aepath,ref,ae_ref,cals,device,Path(args.full_frame_archive))
 print('DONE',out,flush=True)

def write_results(selected,results,frames,out,gm,p0path,j3path,p3path,aepath,ref,aeref,cals,device,full_frame_archive):
 (out/'per_motion_results.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in results))
 fields=tuple(frames[0][1]);frame_payload={k:np.stack([x[k] for _,x in frames]) for k in fields};record_index=np.asarray([a for a,_ in frames],np.int32)
 full_frame_archive.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(full_frame_archive,record_index=record_index,**frame_payload)
 compact_payload={k:v for k,v in frame_payload.items() if k!='support_point_xz'};np.savez_compressed(out/'frame_level_physical_residuals.npz',record_index=record_index,**compact_payload)
 selection={'method':'SHA256 rank within panel category; 9 each and 10 stationary, forced indices 39 and 167','counts':{c:sum(r['category']==c for r in selected) for c in sorted({r['category'] for r in selected})},'motions':[{'panel_index':r['panel_index'],'motion_id':r['motion_id'],'category':r['category'],'frames':r['frames'],'panel_seed':r['paired_generation_seed']} for r in selected]}
 (out/'selected_panel.json').write_text(json.dumps(selection,indent=2)+'\n')
 (out/'calibration_parameters.json').write_text(json.dumps({'P0_native_from_fitted_P3':cals['P0_native'],'J3_common_and_native':cals['J3_native'],'raw_parameter_tensors_from_checkpoints':{'P3':{k:float(v) for k,v in torch.load(p3path,map_location='cpu',weights_only=False).get('state_dict',{}).items() if k.startswith('raw_') or k=='other_pitch_mean'},'J3':{k:float(v) for k,v in torch.load(j3path,map_location='cpu',weights_only=False)['posterior'].items() if k.startswith('raw_') or k=='other_pitch_mean'}}},indent=2)+'\n')
 paths={'panel':PANEL,'generation_manifest':GMAN,'reference_array':REF,'ae_reconstruction_array':AEARR,'p0_checkpoint':p0path,'j3_checkpoint':j3path,'p3_checkpoint':p3path,'ae_checkpoint':aepath,'initializer':BASE,'eval_mean':EM,'eval_std':ES,'train_mean':DATA/'Mean.npy','train_std':DATA/'Std.npy'}
 manifest={'paths':{k:str(v) for k,v in paths.items()},'sha256':{k:sha(v) for k,v in paths.items()},'device':torch.cuda.get_device_name(device),'category_counts':selection['counts'],
  'seed_protocol':'Two shared seeds per original panel batch, base panel seed and base+10000019. Batch members retain official stable token-length sort. Conditions sampled once per motion and held fixed across both seeds, P0/J3 and CFG.',
  'generation':{'MAR':18,'DDPM_steps':50,'temperature':1.,'CFG':[1.,4.5],'teacher_and_text_prior':True},
  'proxy':{'method':'production PhysMARD.differentiable_physics_proxy','mask':'all valid latent tokens masked, padded tokens excluded','estimator':'PIDM-DDIM x_t -> x_1 -> x_0, reduced_steps=0, eta=0','timesteps':list(TS),'raw_and_ema':True},
  'physical_likelihood':'Production PhysMARD.physics_nll and contact_sticking_residual. Primary results use fixed J3 scales. Native P0 uses verified P3 calibration and native J3 uses saved J3 posterior calibration.',
  'pairing':'Initial MAR priorities are fixed per batch seed and passed identically. Global RNG reset before each P0/J3 and CFG generation call.',
  'n_result_records':len(results),'full_frame_archive_external':str(full_frame_archive),'full_frame_archive_sha256':sha(full_frame_archive),'compact_frame_archive_omits':'support_point_xz (full array retained at external path)'}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 summarize(results,frames,selected,out)

def summarize(results,frames,selected,out):
 groups={};
 for r in results:groups.setdefault((r['condition_mode'],r['source'],r['generator_checkpoint'],r['generator_weights'],r['CFG'],r['timestep'],r['calibration']),{}).setdefault(r['panel_index'],[]).append(r)
 metrics=(('nll_sequence_sum_nats','height'),('nll_sequence_sum_nats','pitch'),('nll_sequence_sum_nats','velocity'),('quadratic_residual_energy_sequence_sum','height'),('quadratic_residual_energy_sequence_sum','pitch'),('quadratic_residual_energy_sequence_sum','velocity'),('nll_per_valid_observation_nats','total'),('sticking_speed_cm_s','mean'),('root_mean_speed_m_s',None),('root_relative_joint_velocity_rms_m_s',None))
 summary={'category_counts':{c:sum(r['category']==c for r in selected) for c in sorted({r['category'] for r in selected})},'group_means':{},'paired_P0_minus_J3':{}}
 rng=np.random.default_rng(90177)
 def get(r,m):return r[m[0]] if m[1] is None else r[m[0]][m[1]]
 for k,by in groups.items():
  name='|'.join(map(str,k));summary['group_means'][name]={}
  for metric in metrics:
   vals=[np.mean([get(r,metric) for r in rr if get(r,metric) is not None]) for rr in by.values()]
   vals=np.asarray([v for v in vals if np.isfinite(v)])
   if vals.size:
    boot=np.asarray([rng.choice(vals,len(vals),replace=True).mean() for _ in range(2500)])
    summary['group_means'][name]['.'.join(str(x) for x in metric)]={'n_motions':len(vals),'mean':float(vals.mean()),'median':float(np.median(vals)),'ci95':[float(np.percentile(boot,2.5)),float(np.percentile(boot,97.5))]}
 for key,by in list(groups.items()):
  cond,source,ck,weight,cfg,t,cal=key
  if ck!='P0' or cal!='J3_common':continue
  jk=(cond,source,'J3',weight,cfg,t,cal)
  if jk not in groups:continue
  deltas=[]
  for pid,arr in by.items():
   if pid not in groups[jk]:continue
   b=groups[jk][pid];d={'panel_index':pid,'category':arr[0]['category']}
   for m in metrics:
    a0=[get(x,m) for x in arr];b0=[get(x,m) for x in b];d['.'.join(map(str,m))]=float(np.mean(a0)-np.mean(b0))
   deltas.append(d)
  ckname='|'.join(map(str,(cond,source,weight,cfg,t)));summary['paired_P0_minus_J3'][ckname]={'n_motions':len(deltas),'per_motion':deltas,'metrics':{}}
  for m in metrics:
   name='.'.join(map(str,m));v=np.asarray([d[name] for d in deltas]);boot=np.asarray([rng.choice(v,len(v),replace=True).mean() for _ in range(4000)])
   summary['paired_P0_minus_J3'][ckname]['metrics'][name]={'mean_P0_minus_J3':float(v.mean()),'ci95':[float(np.percentile(boot,2.5)),float(np.percentile(boot,97.5))],'fraction_motions_improved_by_J3':float(np.mean(v>0))}
 (out/'aggregate_statistics.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
 plot_outputs(results,frames,out)

def plot_outputs(results,frames,out):
 lookup={i:d for i,d in frames};cdf={}
 for i,r in enumerate(results):
  if r['calibration']!='J3_common':continue
  if r['source']=='full_MAR_generation':name=f"{r['condition_mode']} {r['generator_checkpoint']} CFG{r['CFG']}"
  elif r['source']=='training_two_call_DDIM' and r['generator_weights']=='ema' and r['timestep'] in (0,19,49):name=f"proxy {r['generator_checkpoint']} t{r['timestep']}"
  elif r['source'] in ('recorded_ground_truth','AE_reconstruction'):name=r['source']
  else:continue
  dat=lookup[i];m=(dat['transition_class']==STICK)&dat['valid_velocity'];cdf.setdefault(name,[]).extend(dat['velocity_speed_cm_s'][m].tolist())
 fig,ax=plt.subplots(figsize=(8,5))
 for name,v in sorted(cdf.items()):
  if v:x=np.sort(v);ax.plot(x,np.arange(1,len(x)+1)/len(x),label=name,lw=1.3)
 ax.set(xlabel='Persistent-sticking support speed (cm/s)',ylabel='ECDF',title='Sticking velocity distribution');ax.set_xlim(left=0);ax.set_ylim(0,1);ax.grid(alpha=.25);ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(out/'sticking_velocity_ecdf.png',dpi=150);plt.close(fig)
 # Timestep curves: mean sequence-summed physical NLL per valid observation.
 p={}
 for r in results:
  if r['source']=='training_two_call_DDIM' and r['condition_mode']=='teacher_conditioned' and r['calibration']=='J3_common' and r['generator_weights']=='ema':p.setdefault((r['generator_checkpoint'],r['timestep']),[]).append(r['nll_per_valid_observation_nats']['total'])
 fig,ax=plt.subplots(figsize=(7,4))
 for ck in ('P0','J3'):ax.plot(TS,[np.mean(p.get((ck,t),[np.nan])) for t in TS],marker='o',label=ck)
 ax.set(xlabel='Diffusion timestep',ylabel='Physical NLL per valid observation (nats)',title='Training-time two-call DDIM proxy');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/'training_proxy_by_timestep.png',dpi=150);plt.close(fig)
 rows={(r['panel_index'],r['seed_slot'],r['generator_checkpoint'],r['CFG']):r for r in results if r['source']=='full_MAR_generation' and r['condition_mode']=='teacher_conditioned' and r['calibration']=='J3_common'}
 fig,axs=plt.subplots(1,2,figsize=(10,4))
 for cfg,col in ((1.,'#2878b5'),(4.5,'#c14953')):
  xs=[];yr=[];yl=[]
  for pid in {r['panel_index'] for r in results if r['source']=='full_MAR_generation'}:
   a=rows.get((pid,0,'P0',cfg));b=rows.get((pid,0,'J3',cfg))
   if a and b:xs.append(a['nll_per_valid_observation_nats']['total']-b['nll_per_valid_observation_nats']['total']);yr.append(a['root_mean_speed_m_s']-b['root_mean_speed_m_s']);yl.append(a['root_relative_joint_velocity_rms_m_s']-b['root_relative_joint_velocity_rms_m_s'])
  axs[0].scatter(xs,yr,label=f'CFG {cfg}',alpha=.65,color=col,s=18);axs[1].scatter(xs,yl,label=f'CFG {cfg}',alpha=.65,color=col,s=18)
 for ax,y in zip(axs,('Root speed reduction P0−J3 (m/s)','Local joint velocity reduction P0−J3 (m/s)')):
  ax.axhline(0,color='k',lw=.6);ax.axvline(0,color='k',lw=.6);ax.set_xlabel('Physical NLL improvement P0−J3 (nats/obs)');ax.set_ylabel(y);ax.grid(alpha=.2);ax.legend()
 fig.suptitle('Physical changes and movement changes');fig.tight_layout();fig.savefig(out/'physical_vs_motion_change.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
