"""Optional NumPy helpers for reproducing the motion67 comparisons.
Use raw 67D RIC and float64 for evaluation. Training tensors may use float32.
The scorer accepts single unpadded world clips, predicted first, reference second.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows

# Recorded panel IDs as stored, including handedness. Preserve leading zeros.
EXTRA_IDS = (
    '000317', '000814', '001212', '001637', '003773', '005264', '005275',
    '005597', '006542', '007654', '007821', '008039', '008984', '009357',
    '010852', '011008', '011310', '011543', '011641', '012901', '013305',
    '013363', 'M000424', 'M000626', 'M001653', 'M002273', 'M002537', 'M003006',
    'M004387', 'M004986', 'M005961', 'M006109', 'M007353', 'M007960', 'M008199',
    'M008454', 'M009207', 'M009433', 'M010082', 'M010182', 'M010275', 'M011833',
    'M012299', 'M012946', 'M013041', 'M013645', 'M013763', 'M014280', 'M014432',
)


def fit_motion67(codes):
    """Unnormalized encoded training crops. Stream moments in float64."""
    total = np.zeros((2, 67))
    sq = np.zeros_like(total)
    count = np.zeros((2, 1))
    for y in codes:
        y = np.asarray(y, dtype=np.float64)
        assert y.ndim == 2 and y.shape[1] == 67 and len(y) > 1
        for k, a in enumerate((y[:-1], y[-1:])):
            total[k] += a.sum(axis=0)
            sq[k] += (a * a).sum(axis=0)
            count[k] += len(a)
    if np.any(count == 0) or not np.isfinite(sq).all():
        raise ValueError("Need finite training crops")
    mu = total / count
    sd = np.sqrt(np.maximum(sq / count - mu**2, 0)).clip(min=1e-7)
    # Root yaw, two horizontal channels and four foot triplets use regular stats.
    for table in (mu, sd):
        table[1, :3] = table[0, :3]
        for j in (7, 8, 10, 11):
            i = 4 + 3 * (j - 1)
            table[1, i:i+3] = table[0, i:i+3]
    return mu, sd

def levels(stat,n):
    out=np.broadcast_to(stat[0],(n,67)).copy()
    out[-1]=stat[-1]
    return out

# Mean pad coefficients from human-rewrite, models/foot_contact/support_geometry.json.
COEFF = np.array([[0.8742025229334831,-0.17766558007718497],[0.8587828885316848,-0.19065765396408593]])

ANK=np.array([7,8])
TOE=ANK+3
TIP=np.array([[1.4024810168743134,.056020757134048464],
              [1.4080958211421966,.0038720518942745212]])
X=np.array([0,2])
FEET=[7,8,10,11]

def foot_offset(v,coef=COEFF):
    # Common evaluation geometry, regularized for vertical bones.
    r=np.sqrt(np.sum(v[...,X]**2,axis=-1)+1.e-16)
    up=v.copy()
    up[...,X]*=(-v[...,1]/r)[...,None]
    up[...,1]=r
    return coef[:,:1]*v+coef[:,1:]*up

def support(w,coef=COEFF):
    return w[:,ANK]+foot_offset(w[:,TOE]-w[:,ANK],coef)

def ric(x):
    """Reconstruct world joints from canonical 67-channel motion."""
    a = np.r_[0., 2 * x[:-1, 0].cumsum()]
    c, s = np.cos(a), np.sin(a)
    w = np.zeros((len(x), 22, 3))
    w[1:, 0, 0] = c[1:] * x[:-1, 1] - s[1:] * x[:-1, 2]
    w[1:, 0, 2] = s[1:] * x[:-1, 1] + c[1:] * x[:-1, 2]
    w[:, 0] = w[:, 0].cumsum(axis=0)
    q = x[:, 4:].reshape(-1, 21, 3)
    w[:, 1:, 0] = c[:, None] * q[:, :, 0] - s[:, None] * q[:, :, 2]
    w[:, 1:, 1] = q[:, :, 1]
    w[:, 1:, 2] = s[:, None] * q[:, :, 0] + c[:, None] * q[:, :, 2]
    w[:, 1:] += w[:, 0:1]
    w[:, 0, 1] = x[:, 3]
    return w

def norm(x):
    return np.linalg.norm(x, axis=-1)

def clipwindow(p,L):
    return windows(p[...,X],L+1,axis=0).swapaxes(-1,-2)
def plant(p,L,h=.03,r=.02):
    # Fixed reference test used before. No reference from predicted motions.
    w=clipwindow(p,L)
    return windows(abs(p[:,:,1])<=h,L+1,axis=0).all(-1)&(norm(w-w[:,:,:1]).max(-1)<=r)
def mask_plant(p,L=10):
    m=plant(p,L)
    mask=np.zeros((len(p)-1,2),bool)
    for i in range(L):mask[i:i+len(m)]|=m
    return mask
def refdata(w,L=10):
    p=support(w)
    m=plant(p,L)
    return p,m,clipwindow(p,L)[m],np.diff(w,axis=0),norm(np.diff(p[...,X],axis=0))>.2/20
CHILD=np.arange(1,22)
PARENT=np.array([0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19])
def bones(w):
    return norm(w[:,CHILD]-w[:,PARENT])
def rms(a):
    return np.sqrt(np.mean(a*a))
def rnorm(a):
    return np.sqrt(np.mean((a*a).sum(-1)))
def jitter(q):
    return q[:,2:-2]-windows(q,5,axis=1).mean(-1)
def score(w,r,cache=None,L=10,full=True):
    p,m,pr,dw,swing=cache or refdata(r,L)
    pt=support(w)
    pw=clipwindow(pt,L)[m]
    err=w-r
    er=err-err[:,0:1]
    dv=np.diff(err,axis=0)
    v=dw+dv
    d=norm(np.diff(pt[...,X],axis=0))
    refd=norm(np.diff(p[...,X],axis=0))
    b=bones(w)-bones(r)
    out=dict(world=rms(err)*100,rel=rms(er[:,1:])*100,root=rnorm(err[:,0][:,X])*100,footpos=rnorm(err[:,FEET])*100,
             rootvel=rnorm(dv[:,0][:,X])*2000,footvel=rnorm(dv[:,FEET])*2000,allvel=rnorm(dv)*2000,
             bone=rms(b)*100,shin=rms(b[:,[6,7]])*100,footbone=rms(b[:,[9,10]])*100,nwin=int(m.sum()))
    if full:
        mm=np.arange(len(dv))%4
        for i in range(4):out['phase'+str(i)]=rnorm(dv[mm==i][:,FEET])*2000
        out.update(jerk=rnorm(np.diff(err[:,FEET],n=3,axis=0))*8000,
                   viswing=100*(d[swing].sum()/refd[swing].sum()-1) if swing.any() else np.nan,
                   rootchange=100*(norm(v[:,0][:,X]).sum()/max(norm(dw[:,0][:,X]).sum(),1e-9)-1),
                   speed=norm(v[:,0][:,X]).mean()*20,
                   bchange=100*(norm(v).sum()/norm(dw).sum()-1),
                   footpad=rnorm(pt-p)*100,peak_shin=np.quantile(abs(b[:,[6,7]]),.95)*100)
        for tag,mar in [('toe',w[:,[10,11]]),('tip',support(w,TIP))]:
            refmar=r[:,[10,11]] if tag=='toe' else support(r,TIP)
            out[tag+'vel']=rnorm(np.diff(mar-refmar,axis=0))*2000
    if m.any():
        e=pw-pr
        out.update(drift=norm(pw[:,-1]-pw[:,0]).mean()*100,
                   drift_err=norm(e[:,-1]-e[:,0]).mean()*100,
                   peak=norm(pw-pw[:,:1]).max(1).mean()*100,
                   jitter=np.sqrt(np.mean(norm(jitter(pw))**2,axis=1)).mean()*1000,
                   jitter_err=np.sqrt(np.mean(norm(jitter(e))**2,axis=1)).mean()*1000,
                   stick=norm(np.diff(pw,axis=1)).mean()*2000,
                   stick_err=norm(np.diff(e,axis=1)).mean()*2000)
    else:
        out.update({n:np.nan for n in ['drift','drift_err','peak','jitter','jitter_err','stick','stick_err']})
    return out

