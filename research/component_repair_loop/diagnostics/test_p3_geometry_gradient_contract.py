"""Check the documented P3 measurement stop-gradient against current training code."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import pytest
import torch
from models.foot_contact.posterior import ManuscriptContactPosterior
from models.foot_contact.geometry import load_support_geometry

def measurement_gradient(detach_measurement):
    torch.manual_seed(19)
    anatomy=load_support_geometry()
    mu=torch.tensor([anatomy[s]['mean'] for s in ('left','right')])
    cov=torch.tensor([anatomy[s]['covariance'] for s in ('left','right')])
    model=ManuscriptContactPosterior(torch.zeros(15),torch.ones(15),mu,cov,text_dim=8,
        encoder_kwargs=dict(hidden=16,heads=2,layers=1),
        population_kwargs=dict(hidden=16),
        prior_kwargs=dict(hidden=16,heads=2,layers=1)).eval()
    prior=model.contact_prior.forward
    model.contact_prior.forward=lambda text,g,sides,frames:prior(text,g.detach(),sides,frames)
    if detach_measurement:
        compatibility=model.compatibility
        model.compatibility=lambda a,t,g,l:compatibility(a,t,g.detach(),l)
    ankle=torch.randn(1,8,3)*.01
    toe=ankle+torch.tensor([.2,0.,0.])
    _,terms=model.posterior_terms(ankle,toe,torch.tensor([8]),torch.tensor([0]),torch.zeros(1,8),
        torch.zeros(1,8,dtype=torch.long),geometry_draws=1,omega_weak=0.,
        geometry_noise=torch.ones(1,1,6))
    grad=torch.autograd.grad(terms['neg_logz'].sum(),terms['geometry'],allow_unused=True)[0]
    return 0. if grad is None else float(grad.norm())

def test_explicit_measurement_detach():
    assert measurement_gradient(True)==0.

@pytest.mark.xfail(strict=True,reason='P3 config records measurement stop-gradient; current posterior_terms differentiates compatibility geometry')
def test_documented_measurement_stop_gradient():
    assert measurement_gradient(False)==0.
