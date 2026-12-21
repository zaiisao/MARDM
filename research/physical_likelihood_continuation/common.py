"""Paths and shared continuation helpers."""
from pathlib import Path
from research.full_dataset_contact_diffusion_recovery.common import *
from models.MARDM import MARDM
from utils.motion_process import recover_from_ric
SOURCE=STORE/'resume.pt'
STORE=Path('/disk1/jaehoon/physical_likelihood_continuation_20261221')
OUT=Path(__file__).resolve().parent

def native(m,b):
    z,l,txt,g,st,*_=b
    return MARDM.forward_loss(m,z,txt,l,geometry=g,contact_states=st,diffusion_objective='native')

def physical(m,b,ae,mu,sd,teacher,**kw):
    z,l,txt,g,st,*_=b
    return m.differentiable_physics_proxy(z,txt,l,decoder=ae.decode,mean=mu,std=sd,
        geometry=g,contact_states=st,contact_calibration={k:float(v) for k,v in teacher.scales().items()},**kw)

def norm(gs):
    return sum(float(g.detach().float().square().sum()) for g in gs if g is not None)**.5

def grads(m):return [p.grad for p in m.parameters() if p.requires_grad]

def cosine(a,b):
    dot=sum(float((x.detach().float()*y.detach().float()).sum()) for x,y in zip(a,b) if x is not None and y is not None)
    return dot/max(norm(a)*norm(b),1e-30)

@torch.no_grad()
def movement(motion,b,mu,sd):
    _,_,_,g,states,_,lens=b
    w=recover_from_ric(motion*sd+mu,22)
    valid=torch.arange(w.shape[1]-1,device=w.device)[None,:]<(lens-1)[:,None]
    rv=torch.diff(w[:,:,0],dim=1).norm(dim=-1)*20
    fv=torch.diff(w[:,:,[10,11]],dim=1).norm(dim=-1)*20
    swing=(states[:,:,1:]==0)&(states[:,:,:-1]==0)&valid[:,None,:]
    return dict(root_m_s=float(rv[valid].mean()),swing_m_s=float(fv.transpose(1,2)[swing].mean()) if swing.any() else None)
