from oracles.reference import *
from fixtures.synthetic import G,S,feet

def test_anchors():
 a,b=feet(); np.testing.assert_allclose(support(a,b,G)[0],[[-.05,0,0],[.15,0,0],[.2,0,0]],atol=1e-15); z,g,x,p,w=enumerate_chain(np.log([.6,.4]),np.log([[1.,2.],[3.,1.]]),np.log([[[.7,.6],[.6,.8]]])); np.testing.assert_allclose(np.exp(z),3.7); np.testing.assert_allclose(w,np.array([1.26,.36,1.44,.64])/3.7); np.testing.assert_allclose(kl(np.array([1,0,0,0,0,0]),np.diag([2,1,1,1,1,1]),np.zeros(6),np.eye(6)),2-.5*np.log(4)); np.testing.assert_allclose(nll(.2,0,.05)+nll(0,0,.05),8+2*np.log(.05)+np.log(2*np.pi))
