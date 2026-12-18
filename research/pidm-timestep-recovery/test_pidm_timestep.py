"""Targeted checks of the PIDM variance, reductions and gradient scaling."""
import numpy as np
import torch
from types import SimpleNamespace
from models.PhysMARD import PhysMARD
from models.foot_contact.geometry import load_support_geometry

def test_pidm_sequence_scaling():
    torch.manual_seed(7)
    b,f=3,8
    joint=torch.randn(b,f,22,3,dtype=torch.float64)*.01
    joint[:,:,7]=torch.tensor([0.,.12,0.])
    joint[:,:,8]=torch.tensor([.2,.12,0.])
    joint[:,:,10]=joint[:,:,7]+torch.tensor([.24,-.04,.01])
    joint[:,:,11]=joint[:,:,8]+torch.tensor([.24,-.04,.01])
    joint.requires_grad_()
    g=load_support_geometry()
    geom=torch.tensor([g[s]['mean'] for s in ('left','right')],dtype=joint.dtype).repeat(b,1,1).requires_grad_()
    states=torch.randint(0,7,(b,2,f))
    lengths=torch.tensor([8,6,4])
    cal=dict(air_height_mean=.1,air_height_sd=.07,contact_height_sd=.025,
             flat_pitch_sd=.1,other_pitch_mean=-.4,other_pitch_sd=.3,
             stick_speed_sd=.06,slide_speed_sd=.22,free_speed_sd=.5)
    diffusion=SimpleNamespace(posterior_log_variance_clipped=np.log([.002,.002,.1]))
    holder=SimpleNamespace(DiffMLPs=SimpleNamespace(train_diffusion=diffusion))
    sig=PhysMARD.physics_variance(holder,torch.tensor([0,1,2]),joint.device,joint.dtype)
    torch.testing.assert_close(sig,torch.tensor([.002,.002,.1],dtype=joint.dtype))
    base=PhysMARD.contact_sticking_residual(joint,geom,states,lengths,contact_calibration=cal,return_terms=True)
    c=.3
    scaled=PhysMARD.contact_sticking_residual(joint,geom,states,lengths,contact_calibration=cal,
                                              return_terms=True,variance_scale=sig/c)
    for key in ('height','pitch','velocity'):
        torch.testing.assert_close(base[key],scaled[key])
        for i in range(b):
            gb=torch.autograd.grad(base[key+'_nll'][i],joint,retain_graph=True)[0]
            gs=torch.autograd.grad(scaled[key+'_nll'][i],joint,retain_graph=True)[0]
            torch.testing.assert_close(gs,gb*c/sig[i],rtol=1e-8,atol=1e-8)
    assert torch.autograd.grad(sum(scaled[k+'_nll'].sum() for k in ('height','pitch','velocity')),
                               geom,allow_unused=True)[0] is None
