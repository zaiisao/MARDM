"""Recovered fixed-intent teacher and latent-fit helpers. See REPORT.md for provenance."""
import numpy as np
import torch
from scipy.sparse import csr_matrix,bmat,eye
from scipy.sparse.linalg import spsolve
from models.foot_contact.geometry import support_point_positions
from utils.motion_process import recover_root_rot_pos,qrot
from models.foot_contact.semantics import classify_contact_transitions, STICK

def solve_knee(hip, ankle_target, knee0, ankle_original):
    # Both segment lengths are measured in the unmodified source pose. The
    # proposed ankle is only the IK endpoint and must not redefine shin length.
    l1=np.linalg.norm(knee0-hip); l2=np.linalg.norm(knee0-ankle_original)
    v=ankle_target-hip; d=np.linalg.norm(v)
    if d<1e-9 or d>l1+l2+1e-8 or d<abs(l1-l2)-1e-8: return None
    u=v/d; x=(l1*l1-l2*l2+d*d)/(2*d); h2=l1*l1-x*x
    if h2 < -1e-7: return None
    center=hip+x*u; radial=knee0-center; radial-=np.dot(radial,u)*u
    rn=np.linalg.norm(radial)
    if rn<1e-8:
        axis=np.array([0.,1.,0.]) if abs(u[1])<.9 else np.array([1.,0.,0.])
        radial=np.cross(u,axis); rn=np.linalg.norm(radial)
    return center+max(h2,0.)**.5*radial/rn

def points(j,g):
    # Exact repository support-point geometry, on CPU.
    ankle=torch.as_tensor(j[:,[7,8]],dtype=torch.float64).permute(1,0,2)
    toe=torch.as_tensor(j[:,[10,11]],dtype=torch.float64).permute(1,0,2)
    geom=torch.as_tensor(g,dtype=torch.float64).reshape(2,6)
    return support_point_positions(ankle,toe,geom).numpy() # [side,T,3,3]

def smooth_field(j,states,g,n,rho=20.):
 p=points(j,g);fields=[];alphas=[];outs=j.copy();
 T=n;D=np.zeros((T-1,T))
 for t in range(T-1):D[t,t]=-1.;D[t,t+1]=1.
 H=eye(T,format='csr')+rho*csr_matrix(D.T@D)
 edges=[]
 for side in range(2):
  stick=np.isin(states[side,:n],[1,3,5]);sup=np.where(states[side,:n]>=5,2,1)
  valid=classify_contact_transitions(torch.from_numpy(states[side,:n-1]),torch.from_numpy(states[side,1:n])).numpy()==STICK;ii=np.flatnonzero(valid)
  if len(ii):
   A=np.zeros((len(ii),T))
   A[np.arange(len(ii)),ii]=-1.;A[np.arange(len(ii)),ii+1]=1.
   A=csr_matrix(A);
   # Destination/current support point uses its fixed state-dependent index.
   delta=np.stack([p[side,ii+1,sup[ii+1],:][:,[0,2]]-p[side,ii,sup[ii],:][:,[0,2]]],axis=0)[0]
   K=bmat([[H,A.T],[A,None]],format='csr')
   c=np.zeros((T,2))
   for d in range(2):
    rhs=np.concatenate([np.zeros(T),-delta[:,d]])
    c[:,d]=spsolve(K,rhs)[:T]
  else:c=np.zeros((T,2))
  # Largest globally feasible scale preserves exact leg segment lengths.
  hid,kid,aid,tid=[(1,4,7,10),(2,5,8,11)][side]
  def feasible(alpha):
   for t in range(T):
    na=j[t,aid]+alpha*np.array([c[t,0],0.,c[t,1]])
    v=na-j[t,hid];dist=np.linalg.norm(v);l1=np.linalg.norm(j[t,kid]-j[t,hid]);l2=np.linalg.norm(j[t,kid]-j[t,aid])
    if dist>l1+l2+1e-8 or dist<abs(l1-l2)-1e-8:return False
   return True
  if feasible(1.):alpha=1.
  else:
   lo,hi=0.,1.
   for _ in range(24):
    mid=(lo+hi)/2
    if feasible(mid):lo=mid
    else:hi=mid
   alpha=lo
  for t in range(T):
   delta=np.array([c[t,0],0.,c[t,1]])*alpha;na=j[t,aid]+delta;kn=solve_knee(j[t,hid],na,j[t,kid],j[t,aid])
   if kn is None:raise RuntimeError('Reachability bisection produced infeasible endpoint')
   outs[t,aid]=na;outs[t,tid]=j[t,tid]+delta;outs[t,kid]=kn
  fields.append(c*alpha);alphas.append(alpha)
 return outs,np.stack(fields),alphas

def bone_lengths(j):
 edges=[(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11)]
 return np.stack([np.linalg.norm(j[...,u,:]-j[...,v,:],axis=-1) for u,v in edges],axis=-1)

def bone_lengths_torch(j):
 edges=[(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11)]
 return torch.stack([torch.linalg.vector_norm(j[...,u,:]-j[...,v,:],dim=-1) for u,v in edges],dim=-1)

def world_to_ric(target,base_physical):
    # Preserve the base root channels/heading and encode corrected world joints
    # into the corresponding root-local HumanML3D RIC channels.
    q,r=recover_root_rot_pos(base_physical[None])
    v=target[None,:,1:].clone();v[...,0]-=r[...,None,0];v[...,2]-=r[...,None,2]
    qexp=q[:,:,None,:].expand(v.shape[:-1]+(4,));local=qrot(qexp,v)
    out=base_physical[None].clone();out[...,4:]=local.reshape(1,target.shape[0],63)
    return out

