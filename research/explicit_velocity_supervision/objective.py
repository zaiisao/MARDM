"""Fixed Gaussian virtual velocity observation on native predicted clean latents."""
import json
from pathlib import Path
import math
import torch
from models.MARDM import MARDM
from models.root_velocity_oracle import root_velocity
from models.canonical_objective import generation_regularizers
from research.oracle_root_velocity.probe import components

def setup_trainable(s):
    for p in s.m.parameters():p.requires_grad_(False)
    net=s.m.DiffMLPs.net
    net.enable_root_velocity()
    vp=net.velocity_embed.weight
    mlp=[p for n,p in net.named_parameters() if not n.startswith(('contact_embed.','velocity_embed.'))]
    for p in mlp+[vp]:p.requires_grad_(True)
    return mlp,vp

def velocity_nll(worlds,v,lens,chol):
    # Full 2D Gaussian, zero target error, per-sequence valid-frame sum.
    rows=[]
    logdet_half=chol.diagonal().log().sum()
    for w in worlds:
        e=root_velocity(w)-v[:,:w.shape[1]]
        valid=(torch.arange(w.shape[1],device=w.device)[None]<lens[:,None])
        valid=valid & (torch.arange(w.shape[1],device=w.device)[None]>0)
        whiten=torch.linalg.solve_triangular(chol,e.reshape(-1,2).T,upper=False).T.reshape_as(e)
        nll=.5*whiten.square().sum(-1)+logdet_half+math.log(2*math.pi)
        rows.append((nll*valid).sum(1).mean())
    return torch.stack(rows).mean()

def forward(s,b,chol,physical=False,metrics=False):
    z,l,txt,g,st,lens,v=b
    native,pred,mask,valid,rec=MARDM.forward_loss(s.m,z,txt,l,geometry=g,
        contact_states=st,root_velocity=v,return_prediction=True,return_vlb=True)
    worlds=[]
    from utils.motion_process import recover_from_ric
    for p in pred.unbind(0):
        dec=s.ae.decode_for_valid_lengths(p,l)
        worlds.append(recover_from_ric(dec.float()*s.sd+s.mu,22))
    vel=velocity_nll(worlds,v,lens,chol)
    out=dict(reconstruction=rec,velocity=vel,native_mse=native)
    if physical:
        terms=[generation_regularizers(s.ae.decode_for_valid_lengths(p,l),
            lengths=l*4,mean=s.mu,std=s.sd,geometry=g.detach(),states=st,
            scales=s.teacher.scales(),sequence_sums=True) for p in pred.unbind(0)]
        out['physical']=sum(.5*torch.stack([t[k] for t in terms]).mean() for k in terms[0])
    if metrics:
        gtworld=__import__('utils.motion_process',fromlist=['recover_from_ric']).recover_from_ric(
            # Ground-truth velocity and support offsets come from recorded features in batch_train.
            # v is sufficient for root error; support-relative target is decoded reference below.
            s.ae.decode_for_valid_lengths(z,l)*s.sd+s.mu,22)
        gt=components(gtworld,g,st,lens)
        parts=[components(w,g,st,lens) for w in worlds]
        def avg(x,mask):
            return (x.square().sum(-1)*mask).sum()/mask.sum().clamp_min(1)
        def avgp(fn):return torch.stack([fn(p) for p in parts]).mean()
        out['metrics']=dict(
            root_error=avgp(lambda p:avg(p['vr']-v[:,None,1:p['vr'].shape[2]+1],p['edge'])),
            root_energy=avgp(lambda p:avg(p['vr'],p['edge'])),
            sticking_energy=avgp(lambda p:avg(p['u'],p['stick'])),
            relative_error=avgp(lambda p:avg(p['vf']-gt['vf'],p['stick'])),
            swing_energy=avgp(lambda p:avg(p['u'],p['swing'])),
            body_energy=avgp(lambda p:avg(torch.diff(p['world']-p['world'][:,:,0:1],dim=1).flatten(2)*20,
                                         p['edge'][:,0])/22))
    return rec+vel,out

def load_chol(path,device):
    c=json.loads(Path(path).read_text())
    return torch.linalg.cholesky(torch.tensor(c['covariance'],device=device,dtype=torch.float32))

def decode_grouped(ae,z,lengths):
    """Use the established per-sequence valid-length decoder without batching."""
    return ae.decode_for_valid_lengths(z,lengths)
