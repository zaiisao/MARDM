"""Pose-conditioned physical readout features at the native output boundary."""
from common import *
from event_physical_fit import load as base_load
from physical_target_projected import decoder
from utils.motion_process import recover_from_ric
import argparse

@torch.no_grad()
def pose(ae,x,l,m,sd):
 y=ae.decode(x.transpose(1,2))
 if y.shape[-1]!=67:y=y.transpose(1,2)
 j=recover_from_ric(y*sd+m,22)
 root=j[:,:,0];ankle=j[:,:,[7,8]]
 speed=torch.nn.functional.pad(torch.diff(root[:,:,[0,2]],dim=1).norm(dim=-1)*20,(0,1))
 cue=torch.stack((root[...,1],ankle[...,1].mean(-1),
  (ankle[...,[0,2]]-root[:,:,None,[0,2]]).norm(dim=-1).mean(-1),speed),-1)
 return cue.reshape(len(x),49,4,4).mean(2)
def expand(f,c,mu,sd):
 c=((c-mu)/sd).clamp(-3,3)
 return torch.cat((f,(f[...,None]*c[...,None,:]).flatten(-2)),-1)
def load(split,dev):
 d=base_load(split,dev);ae=decoder().to(dev)
 z=torch.load(STORE/'pose_physical_stats.pt',map_location=dev,weights_only=True)
 cues=torch.cat([pose(ae,d['x'][i:i+4],d['length'][i:i+4],d['m'],d['sd']) for i in range(0,len(d['x']),4)])
 d['features']=expand(d['features'],cues,z['mean'],z['std'])
 return d
def fit_stats():
 dev=device();d=base_load('train',dev);ae=decoder().to(dev)
 c=torch.cat([pose(ae,d['x'][i:i+4],d['length'][i:i+4],d['m'],d['sd']) for i in range(0,len(d['x']),4)])
 v=c[d['valid']];path=STORE/'pose_physical_stats.pt'
 torch.save(dict(mean=v.mean(0).cpu(),std=v.std(0).clamp_min(1e-4).cpu()),path)
 dump(HERE/'results/pose_physical_stats.json',dict(mean=v.mean(0).cpu().tolist(),std=v.std(0).cpu().tolist(),sha256=sha(path)))
if __name__=='__main__':fit_stats()
