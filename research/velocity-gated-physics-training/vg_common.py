"""Shared initialization for the frozen-posterior native-RIC campaign."""
import hashlib,json,random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.joint_objective import set_joint_trainability,joint_posterior_terms
from train_physmard import load_generator,motion_feet
from utils.datasets import Text2MotionDataset

DATA='/disk4/jaehoon'
ROOT='/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217'
BASE='/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar'
P0=ROOT+'/P0_final_5000/checkpoint_005000.pt'
P3=ROOT+'/P3/posterior_update_64.pt'
P3CFG=ROOT+'/P3/p3_corrected_config.json'
AE='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'
OUT='/disk3/jaehoon/velocity_gated_physics_training_20261220'
SEED=2026122001

def seed(n):
 random.seed(n);np.random.seed(n%2**32);torch.manual_seed(n);torch.cuda.manual_seed_all(n)
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def init(device,training=True):
 seed(SEED)
 d=Path(DATA)/'HumanML3D'
 mn=np.load(d/'Mean.npy').astype('float32');sd=np.load(d/'Std.npy').astype('float32')
 mean=torch.tensor(mn,device=device);std=torch.tensor(sd,device=device)
 ae=AE_models['AE_Model'](input_width=67)
 ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae'])
 ae.to(device).eval().requires_grad_(False)
 model=physmard_manuscript(ae_dim=ae.output_emb_width,cond_mode='text',prediction='xstart',
  use_kl=False,contact_conditioning=True,contact_attention_mode='aligned_local',diffusion_objective='native').to(device)
 p0=load_generator(model,BASE,P0)
 posterior=P3PosteriorConditioner(P3,P3CFG,device).posterior.eval().requires_grad_(False)
 names=tuple(p0['metadata']['trainable_names'])
 set_joint_trainability(model,posterior,'J0',names)
 model.train(training)
 return model,posterior,ae,mean,std,names
def loader():
 d=Path(DATA)/'HumanML3D'
 ds=Text2MotionDataset(np.load(d/'Mean.npy').astype('float32'),np.load(d/'Std.npy').astype('float32'),
  str(d/'train.txt'),'t2m',str(d/'new_joint_vecs'),str(d/'texts'),4,196,20,evaluation=False)
 return DataLoader(ds,batch_size=4,shuffle=True,drop_last=True,num_workers=0,
                   generator=torch.Generator().manual_seed(SEED))
@torch.no_grad()
def prepare(batch,model,post,ae,mean,std,device,s):
 seed(s)
 captions,motion,lengths=batch
 motion=motion.to(device).float();lengths=lengths.to(device).long()
 latent=ae.encode(motion);text=model.encode_text(captions)
 ankle,toe=motion_feet(motion,lengths,mean,std)
 geom,states,*_=joint_posterior_terms(post,ankle,toe,lengths,text)
 return captions,motion,lengths,latent,geom,states
def stream_hash(captions,motion,lengths,geom,states):
 h=hashlib.sha256(json.dumps(list(captions)).encode())
 for x in (motion,lengths,geom,states):h.update(x.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def native(model,z,c,l,g,s):
 return model.forward_loss(z,c,l//4,geometry=g,contact_states=s)[0]
def proxy(model,post,ae,mean,std,z,c,l,g,s):
 return model.differentiable_physics_proxy(z,c,l//4,
  decoder=lambda x:ae.decode_for_valid_lengths(x,l//4),mean=mean,std=std,
  geometry=g,contact_states=s,contact_calibration=post.scales())
def norm(grads):
 return torch.stack([g.detach().float().square().sum() for g in grads if g is not None]).sum().sqrt().item()
def grad(loss,params):
 return torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
