"""Measure orientation and contact boundaries on saved paired terminal outputs."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from models.AE import AE_models
from physmard_direct_profile import load_artifact
from research.physics_ready_contract.adapter import DATA
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices
from verification.direct_consolidation.archived_metrics import BONES
from .summarize import write_json

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--device',default='cuda:2');a=p.parse_args();d=torch.device(a.device)
    ae=AE_models['AE_Model'](input_width=67).to(d).eval().requires_grad_(False)
    ae.load_state_dict(load_artifact('ae'))
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
    rows=[]
    for path in sorted((a.run/'motions').glob('*.npz')):
        with np.load(path) as f:
            w=[torch.as_tensor(f[k],device=d) for k in ('before_world','after_world')]
            z=[torch.as_tensor(f[k],device=d) for k in ('before_latent','after_latent')]
            st=torch.as_tensor(f['states'],device=d).long();g=torch.as_tensor(f['geometry'],device=d)
        ph=[ae.decode(v)[0]*sd+mu for v in z]
        yaw=[np.unwrap(2*np.arctan2(x[:,2].cpu().numpy(),x[:,0].cpu().numpy())) for x in
             [__import__('utils.motion_process',fromlist=['recover_root_rot_pos']).recover_root_rot_pos(x)[0] for x in ph]]
        def velocities(x):
            pts=support_point_positions(x[:,[7,8]].transpose(0,1),x[:,[10,11]].transpose(0,1),g)
            ix=support_indices(st[:,1:])[...,None,None].expand(-1,-1,1,3)
            return (pts[:,1:].gather(2,ix)-pts[:,:-1].gather(2,ix)).squeeze(2)*20
        v=[velocities(x) for x in w];boundary=st[:,1:]!=st[:,:-1]
        def rms(x):return float(x.square().sum(-1).mean().sqrt()) if x.numel() else None
        def bone(x):return torch.stack([(x[:,i]-x[:,j]).norm(dim=-1) for i,j in BONES],-1)
        b0,b1=map(bone,w)
        rows.append(dict(case=path.stem,root_angular_speed_deg_s=[
            float(np.abs(np.diff(y)).mean()*20*180/np.pi) for y in yaw],
            max_root_yaw_change_deg=float(np.abs(yaw[1]-yaw[0]).max()*180/np.pi),
            boundary_support_velocity_change_rms_m_s=rms((v[1]-v[0])[boundary]),
            all_bone_change_max_m=float((b1-b0).abs().max()),
            all_bone_change_rms_m=float((b1-b0).square().mean().sqrt())))
    write_json(a.run/'supplement.json',rows)
if __name__=='__main__':main()
