"""Shared frozen checkpoint, panel and coordinate contracts."""
import hashlib,json,os,random,re
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=Path('/disk4/jaehoon/HumanML3D')
STORE=Path(os.environ.get('CV_STORE','/disk3/jaehoon/component_validation_pipeline_20261219'))
BASE='/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar'
CK='/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217'
P0=CK+'/P0_final_5000/checkpoint_005000.pt'
P3=CK+'/P3/posterior_update_64.pt'
P3CFG=CK+'/P3/p3_corrected_config.json'
J3=CK+'/J3/checkpoint_001000.pt'
AE='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'
RELEASE='/disk1/jaehoon/MARDM/official_repro_assets/MARDM_DDPM_XL/model/latest.tar'
SEED=2026121901
PATHS=dict(base=BASE,p0=P0,p3=P3,p3_config=P3CFG,j3=J3,ae=AE,released=RELEASE)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def seed(n):
 random.seed(n);np.random.seed(n%2**32);torch.manual_seed(n)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(n)
def canonical(s):return str(s).removeprefix('M')
def panel(n=24):
 return json.loads((HERE/'manifests/panel_manifest.json').read_text())['confirmation' if n==64 else 'diagnostic']
def tensors(rows,device):
 mean=torch.tensor(np.load(DATA/'Mean.npy'),device=device).float()
 std=torch.tensor(np.load(DATA/'Std.npy'),device=device).float()
 x=torch.zeros(len(rows),196,67,device=device)
 lens=[]
 for i,r in enumerate(rows):
  raw=np.load(DATA/'new_joint_vecs'/(r['id']+'.npy'))[:,:67].astype('float32')
  start=r.get('start',0);n=r['frames'];raw=raw[start:start+n]
  if len(raw)!=n:raise ValueError(r)
  x[i,:n]=(torch.tensor(raw,device=device)-mean)/std;lens.append(n)
 return x,torch.tensor(lens,device=device),mean,std
def models(device,which='P0',generator=True):
 from models.foot_contact.p3_conditioner import P3PosteriorConditioner
 post=P3PosteriorConditioner(P3,P3CFG,device).posterior
 if not generator:return post
 from models.AE import AE_models
 from models.PhysMARD import physmard_manuscript
 from train_physmard import load_generator
 ae=AE_models['AE_Model'](input_width=67)
 ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae'])
 ae.to(device).eval().requires_grad_(False)
 if which=='released':
  from models.MARDM import MARDM_models
  model=MARDM_models['MARDM-DDPM-XL'](ae_dim=512,cond_mode='text',prediction='epsilon').to(device)
  ck=torch.load(RELEASE,map_location='cpu',weights_only=False)
  inc=model.load_state_dict(ck['ema_mardm'],strict=False)
  if inc.unexpected_keys or any(not k.startswith('clip_model.') for k in inc.missing_keys):
   raise RuntimeError(str(inc))
 else:
  from models.PhysMARD import physmard_manuscript
  model=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,
       contact_conditioning=True,contact_attention_mode='aligned_local').to(device)
  load_generator(model,BASE,P0)
  if which=='J3':
   ck=torch.load(J3,map_location='cpu',weights_only=False)
   inc=model.load_state_dict(ck['ema_contact'],strict=False)
   if inc.unexpected_keys:raise RuntimeError(str(inc))
 model.eval().requires_grad_(False)
 return model,post,ae
def feet(x,l,m,s):
 from models.foot_contact.inference import recover_world_joints,feet_from_world_joints
 j=recover_world_joints(x,l,m,s);a,t,side=feet_from_world_joints(j)
 return j,a.reshape(-1,x.shape[1],3),t.reshape(-1,x.shape[1],3),side
def seed_device():
 device=torch.device(os.environ.get('CV_DEVICE','cuda:0'))
 if device.type=='cuda':
  if not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
  torch.cuda.set_device(device)
 torch.set_num_threads(2)
 return device
