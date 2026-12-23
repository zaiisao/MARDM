"""Synthetic regression tests for motion67. Only NumPy and SciPy are needed."""
import numpy as np
import motion67 as m

def main():
    rng=np.random.default_rng(3407)
    for n in [1,2,3,4,5,7,20,63,64,196,512,2048]:
        x=rng.normal(0,.09,(n,67))
        x[:,1:3]*=.25
        x[:,3]+=1
        y=m.encode(x)
        assert y.shape==x.shape
        assert np.max(abs(x-m.decode(y)))<1.e-7
        perturbed=y+rng.normal(0,.001,y.shape)
        assert np.max(abs(perturbed-m.encode(m.decode(perturbed))))<1.e-7
        p=m.decode(y,True)
        z=y.copy()
        z[:,:4]+=rng.normal(0,.003,(n,4))
        q=m.decode(z,True)
        err=(q-p)[:,[7,8,10,11]]
        assert np.max(abs(err-err[0,:1]))<1.e-8
        assert np.max(abs(err[:,:,1]))<1.e-8
        z=y.copy()
        z[:,4:].reshape(n,21,3)[:,[6,7,9,10]]+=rng.normal(0,.02,(n,4,3))
        err=m.decode(z,True)-p
        unchanged=[i for i in range(22) if i not in [4,5,7,8,10,11]]
        assert np.max(abs(err[:,unchanged]))<1.e-8
        if 2<=n<=196:
            v=rng.normal(0,.08,(n,2,3))
            target=m._B(m._flux(v),m.L,True)
            g,h=rng.normal(size=(2,n,2,3))
            lhs=np.sum(m.centre_vjp(v,g)*h)
            e=1.e-6
            rhs=np.sum((m._inverse_centre(target+e*h)-m._inverse_centre(target-e*h))*g)/(2*e)
            assert np.isclose(lhs,rhs,rtol=1.e-5,atol=1.e-6)
    print('PASS 12 clip lengths, both round trips, root/foot isolation, inverse derivative')
if __name__=='__main__':main()
