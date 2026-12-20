"""Preserve matched baseline bone lengths while retaining edited bone directions."""
from utils.motion_process import recover_from_ric,recover_root_rot_pos,qrot,t2m_kinematic_chain
import torch

def project(y,baseline,mean,std):
 raw=y*std+mean;raw0=baseline*std+mean
 j=recover_from_ric(raw,22);j0=recover_from_ric(raw0,22)
 result={0:j[:,:,0]}
 for chain in t2m_kinematic_chain:
  for parent,child in zip(chain,chain[1:]):
   direction=j[:,:,child]-j[:,:,parent]
   length=(j0[:,:,child]-j0[:,:,parent]).norm(dim=-1,keepdim=True)
   norm=direction.norm(dim=-1,keepdim=True)
   fallback=j0[:,:,child]-j0[:,:,parent]
   unit=torch.where(norm>1e-8,direction/norm.clamp_min(1e-8),fallback/length.clamp_min(1e-8))
   result[child]=result[parent]+unit*length
 joints=torch.stack([result[i] for i in range(1,22)],dim=-2)
 root=j[:,:,0]
 offset=torch.stack((root[...,0],torch.zeros_like(root[...,1]),root[...,2]),-1)
 quat,_=recover_root_rot_pos(raw)
 local=qrot(quat[...,None,:].expand(*joints.shape[:-1],4),joints-offset[...,None,:])
 out=raw.clone();out[...,4:67]=local.reshape(*local.shape[:-2],63)
 return (out-mean)/std
