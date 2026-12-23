"""Shared matched-run normalization and panel loading."""
import os,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.cawd import ric_to_cawd,cawd_to_world_joints
from models.AE import AE_models
import motion67 as m
import panel
BASE=Path('/disk2/janine/sogang_motion67_ae_20261224')
SOURCE=Path(os.environ.get('MOTION67_RUN_DIR',str(BASE/'matched_archive')))

def panels():
 for name,path,key in [('primary',BASE/'native_panel.npz','reference'),('secondary',BASE/'extra_panel.npz','ric')]:
  with np.load(path) as a:
   yield name,[(str(mid),a[key][i,:int(n)].copy()) for i,(mid,n) in enumerate(zip(a['motion_ids'],a['lengths'])) if name=='primary' or str(mid) in panel.EXTRA_IDS]

def arm_dir(arm):
 if arm=='native':return Path(os.environ.get('MOTION67_NATIVE_RUN_DIR',str(BASE/'native_trainonly/run/native')))
 return SOURCE/arm

def stats(arm):
 with np.load(arm_dir(arm)/'normalizer.npz') as a:return a['mean'].copy(),a['std'].copy()

def normalized(raw,arm,mu,sd,device):
 n=len(raw);x=torch.as_tensor(raw,device=device,dtype=torch.float32)[None]
 if arm=='motion67':
  x=torch.tensor(m.encode(raw).astype('float32'),device=device)[None]
  mean=panel.levels(mu,n);std=panel.levels(sd,n)
 elif arm=='cawd':
  x=ric_to_cawd(x)
  mean=panel.levels(mu,n);std=panel.levels(sd,n)
 else:mean=mu[0];std=sd[0]
 return (x-torch.as_tensor(mean,device=device,dtype=x.dtype))/torch.as_tensor(std,device=device,dtype=x.dtype)

def unnormalize(y,arm,mu,sd):
 n=y.shape[1]
 if arm=='native':mean=mu[0];std=sd[0]
 else:mean=panel.levels(mu,n);std=panel.levels(sd,n)
 return y*torch.as_tensor(std,device=y.device,dtype=y.dtype)+torch.as_tensor(mean,device=y.device,dtype=y.dtype)

def load_model(arm,step,device):
 model=AE_models['AE_Model'](input_width=67).to(device).eval()
 ck=torch.load(arm_dir(arm)/f'ae_step{step:05d}.pt',map_location='cpu',weights_only=False)
 model.load_state_dict(ck['model']);return model

def world(y,arm):
 if arm=='motion67':return m.decode(y[0].detach().cpu().numpy().astype('float64'),world=True)
 if arm=='cawd':return cawd_to_world_joints(y.double())[0].detach().cpu().numpy()
 return panel.ric(y[0].detach().cpu().numpy().astype('float64'))
