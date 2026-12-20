"""Differentiable native-evaluation speed and preservation measures."""
from common import *
from physical_direct import NON,BONES
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import classify_contact_transitions,support_indices
from utils.motion_process import recover_from_ric

def observe_mean(ae,x,l,st,g,m,sd):
 yy=ae.decode_for_valid_lengths(x.transpose(1,2),l//4)
 yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
 j=recover_from_ric(yy*sd+m,22)
 a,t,_=feet_from_world_joints(j)
 pts=support_point_positions(a.reshape(-1,196,3),t.reshape(-1,196,3),g.reshape(-1,6)).reshape(-1,2,196,3,3)
 dest=support_indices(st[:,:,1:])[...,None,None].expand(-1,-1,-1,1,3)
 vel=(pts[:,:,1:].gather(3,dest)-pts[:,:,:-1].gather(3,dest)).squeeze(3)*20
 valid=torch.arange(195,device=x.device)[None,None,:]+1<l[:,None,None]
 tc=classify_contact_transitions(st[:,:,:-1],st[:,:,1:])
 def mean(v,mask):return (v*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
 speed=torch.linalg.vector_norm(vel[...,[0,2]],dim=-1)
 stick=(tc==0)&valid;air=(st[:,:,:-1]==0)&(st[:,:,1:]==0)&valid
 s=mean(speed,stick);sw=mean(speed,air)
 root=j[:,:,0][:,:,[0,2]]
 tr=(torch.linalg.vector_norm(torch.diff(root,dim=1),dim=-1)*valid[:,0]).sum(-1)
 bi=BONES.to(x.device);bone=(j[:,:,bi[:,0]]-j[:,:,bi[:,1]]).norm(dim=-1)
 return s,j,tr,sw,stick.any((1,2)),bone

def terms(ae,d,w,ix):
 x,f,valid,l,st,g=[d[k][ix] for k in ('x','features','valid','length','states','geometry')]
 m,sd=d['m'],d['sd']
 with torch.no_grad():s0,j0,tr0,sw0,has,b0=observe_mean(ae,x,l,st,g,m,sd)
 s,j,tr,sw,_,bone=observe_mean(ae,x+(f@w)*valid[...,None],l,st,g,m,sd)
 fr=torch.arange(196,device=x.device)[None]<l[:,None]
 def rms(v):return (((v.square().mean(tuple(range(2,v.ndim)))*fr).sum(-1)/l)+1e-12).sqrt()
 root=rms(j[:,:,0:1]-j0[:,:,0:1]);non=rms(j[:,:,NON]-j0[:,:,NON])
 height=rms(j[:,:,[7,8,10,11],1]-j0[:,:,[7,8,10,11],1])
 bd=((bone-b0).abs()*fr[...,None]).amax((1,2))
 viol=torch.stack((root/.005-1,non/.005-1,bd/.01-1,height/.005-1,
   (.9*tr0-tr)/tr0.clamp_min(.01),(.9*sw0-sw)/sw0.clamp_min(.01)),1)
 return s/s0.clamp_min(1e-6),viol,has,root,non,bd,height,tr-.9*tr0,sw-.9*sw0
