"""Per-foot metrics from the matched PhysMARD audit at b78a1370."""
import numpy as np

FPS = 20
SD = 0.020287618041038513
norm = lambda a: np.linalg.norm(a, axis=-1)
def both(x): return x[:,:-1] & x[:,1:]

def plans(s):
    # Matches models/foot_contact/geometry.py, including mixed same-region edges.
    p,q = s[:,:-1],s[:,1:]
    stick = (p==q) & np.isin(p,[1,3,5])
    same = (p>0) & (q>0) & ((p-1)//2 == (q-1)//2)
    slide = (p==q) & np.isin(p,[2,4,6])
    return dict(ALL=np.ones_like(stick), AIR=both(s==0), STICK=stick, SLIDE=slide,
                MIXED=same & ~(stick | slide), SLIDE_LEGACY=same & ~stick)

def feet(w,g,s):
    # [side, time, ankle/toe, xyz], never average across sides before masking.
    x = w[:,[7,10,8,11]].reshape(len(w),2,2,3).transpose(1,0,2,3)
    ankle = x[:,:,0]
    d = x[:,:,1]-ankle
    length = norm(d)[...,None]
    if np.any(length==0) or not np.isfinite(x).all(): raise ValueError('Invalid ankle/toe')
    u = d/length
    up = np.array([0.,1.,0.])-u*u[...,1:2]
    if np.any(norm(up)==0): raise ValueError('Vertical foot')
    perp = up/norm(up)[...,None]
    points = ankle[:,:,None,:]+np.einsum('stkd,spk->stpd',
        np.stack((d,length*perp),axis=2),g.reshape(2,3,2))
    h = points[...,1].min(axis=2)
    v = np.diff(x,axis=1)*FPS
    pv = np.diff(points,axis=1)*FPS
    idx = np.where(s[:,1:]>=5,2,1)
    sv = np.take_along_axis(pv,idx[...,None,None],axis=2)[:,:,0]
    return dict(x=x,h=h,v=v,sv=sv,acc=norm(np.diff(v,axis=1)*FPS).mean(-1),
                speed_m_s=norm(v).mean(-1),horizontal_m_s=norm(v[...,[0,2]]).mean(-1),
                abs_vertical_m_s=np.abs(v[...,1]).mean(-1),
                clearance_m=(h[:,:-1]+h[:,1:])/2)

def measure(f,m,plan):
    values={k:float(f[k][m].mean()) for k in
            ['speed_m_s','horizontal_m_s','abs_vertical_m_s','clearance_m']}
    if plan in ('SLIDE','STICK','MIXED','SLIDE_LEGACY'):
        values['support_horizontal_m_s']=float(norm(f['sv'][m][:,[0,2]]).mean())
    a=f['acc'][both(m)]
    if a.size: values['acceleration_m_s2']=float(a.mean())
    disp=[]
    for side,mask in enumerate(m):
        bounds=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
        for start,end in bounds:
            delta=(f['sv'][side,start:end].sum(0)/FPS if plan in ('SLIDE','STICK','MIXED','SLIDE_LEGACY')
                   else f['x'][side,end]-f['x'][side,start])
            disp.append(norm(delta[...,[0,2]]).mean())
    values['interval_net_horizontal_m']=float(np.mean(disp))
    return values
