import math
import torch
from models.correlated_sticking import sticking_nll, episode_groups


def test_zero_uncertainty_value_and_gradient():
    torch.manual_seed(3)
    v=torch.randn(3,2,8,2,dtype=torch.double,requires_grad=True)
    mask=torch.rand(3,2,8)>.4
    got=sticking_nll(v,mask,.37,0.)
    expected=.5*((v/.37).square().sum(-1)*mask).sum()/3
    torch.testing.assert_close(got,expected)
    a,=torch.autograd.grad(got,v,retain_graph=True)
    b,=torch.autograd.grad(expected,v)
    torch.testing.assert_close(a,b)


def test_segmentation_padding_single_empty():
    mask=torch.tensor([[[1,1,0,1,0,0],[0,0,1,1,1,0]],
                       [[0,0,0,0,0,0],[1,0,0,0,0,0]]],dtype=torch.bool)
    assert episode_groups(mask)=={2:[(0,0,0)],1:[(0,0,3),(1,1,0)],3:[(0,1,2)]}
    v=torch.randn(2,2,6,2,dtype=torch.double,requires_grad=True)
    loss=sticking_nll(v,mask,.4,.02)
    g,=torch.autograd.grad(loss,v)
    assert torch.isfinite(loss) and torch.isfinite(g).all()
    assert not g[~mask].any()
    empty=sticking_nll(v,mask&False,.4,.02)
    assert empty==0
    assert not torch.autograd.grad(empty,v)[0].any()


def test_dense_gaussian_reference():
    v=torch.tensor([[[[.1,.2],[.3,-.1],[.2,.4]]]],dtype=torch.double,requires_grad=True)
    mask=torch.ones(1,1,3,dtype=torch.bool)
    ss,sp=.4,.02
    d=(torch.eye(4,dtype=torch.double)[1:]-torch.eye(4,dtype=torch.double)[:-1])/.05
    cov=ss**2*torch.eye(3,dtype=torch.double)+sp**2*d@d.T
    x=v[0,0]
    # Two axes, minus the historical independent-normalizer constant.
    ref=.5*(x*torch.linalg.solve(cov,x)).sum()+torch.linalg.slogdet(cov).logabsdet-3*math.log(ss**2)
    got=sticking_nll(v,mask,ss,sp)
    torch.testing.assert_close(got,ref)
    torch.testing.assert_close(torch.autograd.grad(got,v,retain_graph=True)[0],torch.autograd.grad(ref,v)[0])
