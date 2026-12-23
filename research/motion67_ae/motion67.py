"""Independent NumPy/SciPy reference for the selected 67D representation.

One unpadded clip per call. Input and output are unnormalized. Metres, 20 Hz.
Use encode(ric), decode(code) or decode(code, world=True). Re-encode crops.
The functions never use ground labels or the sampled geometry.
"""
import numpy as np
from scipy.fft import dct, idct, dst
from scipy.linalg import solve_banded

# Zero-based indices after removing joint 0 (pelvis).
KNEE, ANKLE, TOE = [3,4], [6,7], [9,10]
XZ = [0,2]
L, S, A, F = .075, .005, .014, 2.
K, ALPHA = .67, .875

def _valid(value):
    x=np.asarray(value,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=67 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Pass a finite, unpadded [T,67] motion with T >= 1')
    return x

def _rotate(x,t):
    z=x.copy()
    z[...,0]=np.cos(t)*x[...,0]-np.sin(t)*x[...,-1]
    z[...,-1]=np.sin(t)*x[...,0]+np.cos(t)*x[...,-1]
    return z

def _B(x,l,inv=False):
    """Apply the square root of l^2 I + D.T D, or its inverse."""
    n=len(x)
    w=np.hypot(l,2*np.sin(np.pi*np.arange(n)/(2*n))).reshape((-1,)+(1,)*(x.ndim-1))
    u=dct(x,axis=0,norm='ortho')
    return idct(u/w if inv else u*w,axis=0,norm='ortho')

def _pinned(x,inv=False):
    # Input contains r[1] through r[T]. Root position r[0] is fixed at zero.
    n=len(x)
    u=dst(np.concatenate([x,x[::-1]]),type=1,norm='ortho',axis=0)
    w=np.hypot(.015,2*np.sin(np.pi*(1+np.arange(2*n))/(4*n+2)))[:,None]
    return dst(u/w if inv else u*w,type=1,norm='ortho',axis=0)[:n]

def _dt(x):
    a=np.zeros_like(x,shape=(1,)+x.shape[1:])
    return -np.diff(x,axis=0,prepend=a,append=a)

def _flux(p):
    v=np.diff(p,axis=0)
    return L*L*p+_dt(v*(1+A/(S+abs(v))+F*abs(v)))

def _energy(p,b):
    r=abs(np.diff(p,axis=0))
    return np.sum(.5*L*L*p*p-p*b)+np.sum(.5*r*r+A*(r-S*np.log1p(r/S))+F*r**3/3)

def _solve(p,rhs):
    if len(p)==1:
        return rhs/(L*L)
    v=abs(np.diff(p,axis=0))
    w=1+A*S/(S+v)**2+2*F*v
    w=np.concatenate([w,np.zeros_like(w[:1])]).ravel(order='F')
    ab=np.zeros((3,len(w)))
    ab[0,1:]=-w[:-1]
    ab[1]=L*L+w
    ab[1,1:]+=w[:-1]
    ab[2]=-w
    return solve_banded((1,1),ab,rhs.ravel(order='F')).reshape(p.shape,order='F')

def _inverse_centre(y):
    # This solves the unique inverse coordinate map, with no external target.
    b=_B(y,L)
    p=_B(y,L,True)
    for _ in range(50):
        r=_flux(p)-b
        mag=np.max(abs(r))
        if mag<1.e-11:
            return p
        step=_solve(p,r)
        if mag>1.e-6:
            old=_energy(p,b)
            for _ in range(40):
                if _energy(p-step,b)<=old+1.e-13*max(1,abs(old)):
                    break
                step*=.5
        p-=step
    raise ArithmeticError('Inverse residual above tolerance')

def centre_vjp(centre,grad):
    """Implicit transpose derivative of _inverse_centre at its solution."""
    return _B(_solve(centre,grad),L)

def _reverse(x):
    return np.concatenate([.9*x[1:]-x[:-1],-.1*x[-1:]])

def _undo(y):
    x=-y.copy()
    x[-1]*=10
    for t in range(len(y)-2,-1,-1):
        x[t]+=.9*x[t+1]
    return x

def encode(ric):
    x=_valid(ric)
    yaw=np.r_[0.,2*np.cumsum(x[:,0])]
    d=_rotate(x[:,1:3],yaw[1:])
    r=np.vstack([np.zeros((1,2)),d.cumsum(axis=0)])
    root=_B(_pinned(r[1:]),1.)
    q=_rotate(x[:,4:].reshape(-1,21,3),yaw[:-1,None])
    v=q[:,TOE]-q[:,ANKLE]
    m=q[:,ANKLE]+ALPHA*v
    m[:,:,XZ]+=(r[:-1]-r[:-1].mean(0))[:,None]
    q[:,KNEE]-=K*q[:,ANKLE]
    z=_reverse(q)
    z[:-1,:,XZ]+=d[:-1,None]
    u=_B(_flux(m),L,True)
    h=_B(v,.25)
    z[:,ANKLE],z[:,TOE]=u-h,u+h
    return np.column_stack([x[:,0],root,_reverse(x[:,3:4]),z.reshape(len(x),63)])

def decode(code,world=False):
    y=_valid(code)
    r=np.vstack([np.zeros((1,2)),_pinned(_B(y[:,1:3],1.,True),True)])
    d=np.diff(r,axis=0)
    z=y[:,4:].reshape(-1,21,3).copy()
    u=(z[:,TOE]+z[:,ANKLE])/2
    v=_B((z[:,TOE]-z[:,ANKLE])/2,.25,True)
    m=_inverse_centre(u)
    m[:,:,XZ]+=(r[:-1].mean(0)-r[:-1])[:,None]
    z[:-1,:,XZ]-=d[:-1,None]
    q=_undo(z)
    q[:,ANKLE]=m-ALPHA*v
    q[:,TOE]=m+(1-ALPHA)*v
    q[:,KNEE]+=K*q[:,ANKLE]
    h=_undo(y[:,3:4])
    if world:
        q[:,:,XZ]+=r[:-1,None]
        pelvis=np.column_stack([r[:-1,0],h,r[:-1,1]])
        return np.concatenate([pelvis[:,None],q],axis=1)
    yaw=np.r_[0.,2*np.cumsum(y[:,0])]
    return np.column_stack([y[:,0],_rotate(d,-yaw[1:]),h,
                            _rotate(q,-yaw[:-1,None]).reshape(len(y),63)])

def valid_batch(x,lengths,operation):
    """Pass encode, decode or lambda x: decode(x,world=True) as operation."""
    if len(lengths)!=len(x):
        raise ValueError('One length per input motion required')
    out=[]
    for a,n in zip(x,lengths):
        if not (0<n<=len(a)):
            raise ValueError('Invalid length')
        b=operation(a[:n])
        out.append(np.pad(b,[(0,len(a)-n)]+[(0,0)]*(b.ndim-1)))
    return np.stack(out)
