"""Project a velocity readout away from average decoder root sensitivity."""
from common import *
from physical_velocity_features import load,decoder,evaluate
from utils.motion_process import recover_root_rot_pos

def fit():
 torch.set_num_threads(2);torch.manual_seed(20261221)
 ae=decoder();z,x,mask,st,g,lens,m,sd=load('train')
 # Random output probes estimate the shared per-token root Jacobian Gram.
 C=torch.zeros(512,512,dtype=torch.float64)
 for i in range(0,32,4):
  v=x[i:i+4].detach().requires_grad_(True)
  yy=ae.decode(v.permute(0,2,1))
  if yy.shape[-1]!=67:yy=yy.permute(0,2,1)
  rot,root=recover_root_rot_pos(yy*sd+m)
  fr=torch.arange(196)[None]<lens[i:i+4,None]
  rootout=torch.cat((root,rot[...,2:3]),-1)*fr[...,None]
  for k in range(4):
   probe=torch.randn_like(rootout)
   grad=torch.autograd.grad((rootout*probe).sum(),v,retain_graph=k<3)[0]
   grad=grad[mask[i:i+4]].double()
   C+=grad.T@grad
 C=(C+C.T)/2
 w=torch.load(STORE/'physical_velocity_features.pt',weights_only=True)['w'].double()
 eig,U=torch.linalg.eigh(C);eig=eig.clamp_min(0)
 coeff=w@U
 energy=coeff.square().sum(0)*eig
 # Pick the unique ridge strength reducing estimated root sensitivity by 90%.
 lo,hi=0.,1.
 def e(lam):return float((energy/(1+lam*eig).square()).sum())
 target=e(0)*.1
 while e(hi)>target:hi*=2
 for _ in range(60):
  mid=(lo+hi)/2
  if e(mid)>target:lo=mid
  else:hi=mid
 P=(U/(1+hi*eig)[None,:])@U.T
 torch.save(P.float(),STORE/'physical_root_projector.pt')
 wp=(coeff/(1+hi*eig))@U.T
 out=STORE/'physical_velocity_features_root.pt'
 torch.save(dict(w=wp.float()),out)
 dump(HERE/'results/physical_root_projection_fit.json',dict(sha256=sha(out),lambda_value=hi,
  estimated_root_energy_ratio=e(hi)/e(0),training_sequences=32,probes_per_sequence_batch=4))
 print('projected',sha(out),flush=True)
if __name__=='__main__':
 fit();evaluate('_root')
