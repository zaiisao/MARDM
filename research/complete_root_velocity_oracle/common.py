"""Shared data and measurement helpers for the root-velocity oracle."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from models.root_velocity_oracle import root_velocity,enforce_root_velocity
from research.canonical_physics_continuation.evaluate import PANEL,ARCHIVE
from research.upstream_aligned_continuation.run import DATA
from research.oracle_root_velocity.probe import components
from research.oracle_root_velocity_training.evaluation import measure
from utils.motion_process import recover_from_ric

def batch_train(s,items,seed):
    _,l,txt,g,st,raw,lens=s.adapter.batch(items,seed_value=seed,crop=True)
    valid=torch.arange(raw.shape[1],device=s.d)[None]<lens[:,None]
    x=torch.where(valid[...,None],(raw-s.mu)/s.sd,0.)
    x=F.pad(x,(0,0,0,196-x.shape[1]))
    st=F.pad(st,(0,196-st.shape[-1]))
    with torch.no_grad():
        z=s.ae.encode(x)
        world=recover_from_ric(F.pad(raw,(0,0,0,196-raw.shape[1])),22)
        v=root_velocity(world)
        v=torch.where((torch.arange(196,device=s.d)[None]<lens[:,None])[...,None],v,0.)
    return z,l,txt,g,st,lens,v

def panel_batches(s,val,indices=None):
    rows=json.loads(PANEL.read_text())['rows']
    wanted=set(range(len(rows))) if indices is None else set(indices)
    for start in range(0,len(rows),4):
        if start not in wanted and not any(i in wanted for i in range(start,min(start+4,len(rows)))):
            continue
        batch=rows[start:start+4]
        with np.load(ARCHIVE/f'step_02000_{start:03d}.npz') as ar:
            lens=torch.as_tensor(ar['lengths'],device=s.d).long()
            states=torch.as_tensor(ar['states'],device=s.d).long()
            ref_archive=torch.as_tensor(ar['reference'],device=s.d)
        raw=torch.zeros(len(batch),int(lens.max()),67,device=s.d)
        for j,r in enumerate(batch):
            i,_,a,b=r['entry'];L=int(lens[j]);mid=val['motions'][i]['mid']
            assert L==min(b-a,196)//4*4
            x=np.load(DATA/'new_joint_vecs'/f'{mid}.npy')[a:a+L,:67].astype('float32')
            assert len(x)==L
            raw[j,:L]=torch.from_numpy(x).to(s.d)
        ref=recover_from_ric(raw,22)
        for j,L in enumerate(lens.tolist()):
            torch.testing.assert_close(ref[j,:L],ref_archive[j,:L],rtol=1e-5,atol=2e-5)
        v=root_velocity(ref)
        valid=torch.arange(raw.shape[1],device=s.d)[None]<lens[:,None]
        v=torch.where(valid[...,None],v,0.)
        txt=s.emb[[r['entry'][1] for r in batch]].to(s.d,dtype=torch.float32)
        geom=s.teacher.smpl_mean.reshape(1,12).expand(len(batch),-1)
        yield start,batch,torch.tensor([start+j in wanted for j in range(len(batch))],device=s.d),raw,ref,lens,states,v,txt,geom

def variant_velocity(v,lens,kind):
    if kind=='correct':return v
    if kind=='zero':return torch.zeros_like(v)
    if kind=='half':return v*.5
    if kind=='increased':return v*1.5
    if kind=='shifted':
        out=torch.zeros_like(v)
        for j,L in enumerate(lens.tolist()):
            out[j,1:L]=v[j,1:L].roll(12,0)
        return out
    raise ValueError(kind)

def extra_measure(world,ref,g,states,sc):
    row=measure(world,ref,g,states,sc)
    rel=world-world[:,0:1]
    row['root_relative_body_speed_m_s']=float(torch.diff(rel,dim=0).norm(dim=-1).mean()*20)
    changes=states[:,1:]!=states[:,:-1]
    p=components(world[None],g.reshape(1,12),states[None],torch.tensor([len(world)],device=world.device))
    boundary=p['vf'][0].norm(dim=-1)[changes]
    row['contact_boundary_relative_speed_m_s']=float(boundary.max()) if boundary.numel() else None
    return row
