"""Frozen Arm C adapter and native generator initialization."""
import hashlib,json,random,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from train_physmard import load_generator
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.region_balanced_contact_training.train import build
from research.region_balanced_contact_training.eval_prior import n,posterior_logs,sample_posterior
from utils.motion_process import recover_from_ric
DATA=Path('/disk4/jaehoon/HumanML3D')
CACHE=Path('/disk3/jaehoon/full_dataset_contact_20261221')
ARM=Path('/disk3/jaehoon/full_dataset_frozen_20261221')
STORE=Path('/disk3/jaehoon/full_dataset_contact_diffusion_recovery_20261221')
OUT=Path(__file__).parent
AE=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
BASE=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')
P0=Path('/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P0_final_5000/checkpoint_005000.pt')
C1=ARM/'C_frozen_stage1_best_3407.pt'
C2=ARM/'C_frozen_stage2_best_3407.pt'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def seed(s=3407):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def verify():
    manifest=json.loads((ROOT/'research/full_dataset_frozen_likelihood/TRAINING_CONFIG.json').read_text())['checkpoints']
    for p in (C1,C2):
        if sha(p)!=manifest[p.name]['sha256']:raise RuntimeError(f'Hash mismatch {p}')
    inputs=json.loads((OUT/'inputs.json').read_text())
    for key,p in [('P0',P0),('base',BASE),('AE',AE)]:
        if sha(p)!=inputs[key]['sha256']:raise RuntimeError(f'Hash mismatch {p}')
    assert sha(AE)=='a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79'
def load_frozen(device):
    train=torch.load(CACHE/'train_data.pt',map_location='cpu',weights_only=False)
    val=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
    # Config C contact model has no learned geometry.
    mean,cov,*_=load_smpl_buffers()
    dummy=torch.zeros(15);sd=torch.ones(15)
    teacher=build('A',mean,cov,dummy,sd,device).eval().requires_grad_(False)
    teacher.load_state_dict(torch.load(C1,map_location=device,weights_only=True)['state_dict'])
    deployment=build('A',mean,cov,dummy,sd,device).eval().requires_grad_(False)
    deployment.load_state_dict(torch.load(C2,map_location=device,weights_only=True)['state_dict'])
    ae=AE_models['AE_Model'](input_width=67).to(device).eval().requires_grad_(False)
    ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae'])
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=device,dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=device,dtype=torch.float32)
    return train,val,emb,teacher,deployment,ae,mu,sd
def generator(device):
    m=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,
                          contact_conditioning=True,contact_attention_mode='aligned_local').to(device)
    load_generator(m,BASE,P0)
    for name,p in m.named_parameters():p.requires_grad_(not name.startswith('clip_model.'))
    return m
def entries(ds):
    return [(i,c,a,b) for i,pairs in enumerate(ds['pairs']) for c,a,b,_,_ in pairs if b-a>=4]
class Adapter:
    def __init__(self,ds,emb,teacher,ae,mu,sd,device):
        self.ds=ds;self.emb=emb;self.teacher=teacher;self.ae=ae;self.mu=mu;self.sd=sd;self.d=device
        self.raw={};self.paths={}
    def raw_motion(self,i):
        if i not in self.raw:
            mid=self.ds['motions'][i]['mid']
            self.raw[i]=np.load(DATA/'new_joint_vecs'/f'{mid}.npy')[:,:67].astype('float32')
        return self.raw[i]
    @torch.no_grad()
    def batch(self,items,seed_value=0,crop=False):
        rng=np.random.default_rng(seed_value);selected=[]
        for i,c,a,b in items:
            if b-a>196:
                a+=int(rng.integers(0,b-a-196+1)) if crop else 0;b=a+196
            b=a+((b-a)//4)*4
            selected.append((i,c,a,b))
        lens=torch.tensor([b-a for i,c,a,b in selected],device=self.d)
        T=int(lens.max());B=len(selected)
        raw=torch.zeros(B,T,67,device=self.d)
        for j,(i,c,a,b) in enumerate(selected):
            raw[j,:b-a]=torch.from_numpy(self.raw_motion(i)[a:b]).to(self.d)
        txt=self.emb[[c for i,c,a,b in selected]].to(self.d,dtype=torch.float32)
        states=torch.zeros(B,2,T,dtype=torch.long,device=self.d)
        missing=[j for j,key in enumerate(selected) if key not in self.paths]
        if missing:
            world=recover_from_ric(raw,22)
            ix=torch.tensor(missing,device=self.d)
            ankles=torch.stack((world[ix,:,7],world[ix,:,8]),dim=1).reshape(-1,T,3)
            toes=torch.stack((world[ix,:,10],world[ix,:,11]),dim=1).reshape(-1,T,3)
            sides=torch.tensor([0,1]*len(missing),device=self.d)
            ll=lens[ix].repeat_interleave(2);gg=self.teacher.smpl_mean[sides]
            f,e=self.teacher.compatibility(ankles,toes,gg,ll)
            ini,edge=self.teacher.contact_prior(txt[ix].repeat_interleave(2,0),gg,sides,T)
            q,x,*_=posterior_logs(n(ini),n(f),n(edge+e),ll.cpu().numpy())
            u=rng.random((len(missing)*2,1,T))
            paths=sample_posterior(q,x,u)[:,0].reshape(len(missing),2,T)
            for mi,j in enumerate(missing):
                key=selected[j];L=key[3]-key[2]
                self.paths[key]=paths[mi,:,:L].copy()
        for j,key in enumerate(selected):
            L=key[3]-key[2]
            states[j,:,:L]=torch.from_numpy(self.paths[key]).to(self.d)
        geom=self.teacher.smpl_mean[torch.tensor([0,1],device=self.d)].reshape(1,12).expand(B,-1)
        z=self.ae.encode((raw-self.mu)/self.sd)
        return z,lens//4,txt,geom,states,raw,lens
