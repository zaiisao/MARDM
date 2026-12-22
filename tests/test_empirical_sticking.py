import math
import numpy as np
import torch
from models.empirical_sticking import EmpiricalSticking,lag_matrix
from models.correlated_sticking import sticking_nll

def test_zero_and_diagonal_recover():
    n=5;ss=.03;sp=.014
    v=torch.randn(2,2,n,2,dtype=torch.double,requires_grad=True)
    m=torch.ones(2,2,n,dtype=torch.bool)
    for sigma in (0.,sp):
        cov=np.eye(2*(n+1))*sigma**2
        obj=EmpiricalSticking(np.zeros((n+1,2,2)),{n:cov})
        a=obj(v,m,ss);b=sticking_nll(v,m,ss,sigma)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(torch.autograd.grad(a,v,retain_graph=True)[0],
                                   torch.autograd.grad(b,v,retain_graph=True)[0])

def test_full_normalized_gaussian_and_padding():
    rng=np.random.default_rng(4);n=3
    x=rng.normal(size=(8,8))*.01;p=x@x.T
    obj=EmpiricalSticking(np.zeros((n+1,2,2)),{n:p})
    v=torch.randn(1,1,5,2,dtype=torch.double,requires_grad=True)
    mask=torch.tensor([[[1,1,1,0,0]]],dtype=torch.bool)
    d=torch.as_tensor(np.kron(np.diff(np.eye(n+1),axis=0)*20,np.eye(2)))
    cov=.04**2*torch.eye(2*n,dtype=torch.double)+d@torch.as_tensor(p)@d.T
    ref=-torch.distributions.MultivariateNormal(torch.zeros(2*n,dtype=torch.double),covariance_matrix=cov).log_prob(v[0,0,:n].flatten())
    got=obj(v,mask,.04,full_normalizer=True)
    torch.testing.assert_close(got,ref)
    g,=torch.autograd.grad(got,v)
    assert not g[:,:,n:].any()

def test_lag_block_orientation():
    l=np.array([[[2.,.2],[.2,1.]],[[.5,.3],[.1,.4]]])
    a=lag_matrix(l,2)
    np.testing.assert_array_equal(a[:2,2:],l[1])
    np.testing.assert_array_equal(a[2:,:2],l[1].T)
