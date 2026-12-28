"""CPU audit of two matched evaluate_quality.py NPZ panels. Requires NumPy only.
python per_foot_audit.py A.npz B.npz --out raw1000
Use separate output directories for raw and EMA. GT is stratified by observed
height only, since deployment plans are not labels for a recorded performance.
Use observed=any, sd=1 for prescribed motion, independent of height. SLIDE requires
the same slide state twice. MIXED denotes same-region stick/slide changes.
SLIDE_LEGACY combines both.
Speeds average ankle and toe magnitudes on the selected foot. Acceleration
requires two consecutive selected edges. Net displacement is per contiguous
interval. Matched comparisons use identical foot and time edges in A and B.
Bootstrap unit is a panel row, aggregating its feet before sampling.
For edge_fraction, A and B are the fractions of planned edges meeting the
height rule in each arm. For speed, paired_A and paired_B include only
identical eligible foot edges in both arms. Threshold crossings and deep
penetration are omitted from ground and air, but included in any.
"""
import argparse, csv
from pathlib import Path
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

def write(path,rows):
    with path.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('A')
    parser.add_argument('B')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    def load(path):
        with np.load(path,allow_pickle=False) as z:
            return {k:z[k] for k in ('world','gt_world','states','geometry','lengths','captions')}
    A,B=load(args.A),load(args.B)
    for k in A.keys()-{'world'}:
        if not np.array_equal(A[k],B[k]): raise ValueError('Unmatched '+k)
    if A['world'].shape!=B['world'].shape: raise ValueError('Unmatched panels')
    rows=[]
    for i,n in enumerate(A['lengths'].reshape(-1)):
        n=int(n)
        s=A['states'][i,:,:n]
        if s.shape!=(2,n) or not np.isin(s,np.arange(7)).all(): raise ValueError('Bad states')
        fs=[feet(w[i,:n].astype(float),A['geometry'][i],s)
            for w in (A['world'],B['world'],A['gt_world'])]
        for sd in [1,2]:
            masks=[dict(any=np.ones((2,n-1),bool),ground=both(abs(f['h'])<=sd*SD),
                        air=both(f['h']>sd*SD)) for f in fs]
            for name,p in plans(s).items():
                for geo in ('any','ground','air'):
                    if name=='ALL' and geo=='any': continue
                    selections=[p & a[geo] for a in masks]
                    for foot,side in (('left',0),('right',1),('both',None)):
                        eligible=p.copy()
                        if side is not None:
                            eligible[1-side]=False
                        selected=[]
                        for mask in selections:
                            m=mask.copy()
                            if side is not None:
                                m[1-side]=False
                            selected.append(m)
                        shared=selected[0]&selected[1]
                        for arm,j,m in [('A',0,selected[0]),('B',1,selected[1]),
                                        ('GT',2,selected[2]),('A_matched',0,shared),
                                        ('B_matched',1,shared)]:
                            if arm=='GT' and name!='ALL': continue
                            row=dict(source=i,sd=sd,plan=name,observed=geo,foot=foot,arm=arm,
                                     eligible_edges=int(eligible.sum()),edges=int(m.sum()),
                                     left_edges=int(m[0].sum()),right_edges=int(m[1].sum()))
                            if m.any(): row.update(measure(fs[j],m,name))
                            rows.append(row)
    args.out.mkdir(exist_ok=True,parents=True)
    write(args.out/'per_source.csv',rows)
    rng=np.random.default_rng(3407)
    summaries=[]
    for sd,name,geo,foot in sorted({(r['sd'],r['plan'],r['observed'],r['foot']) for r in rows}):
        group=[r for r in rows if (r['sd'],r['plan'],r['observed'],r['foot'])==(sd,name,geo,foot)]
        data={arm:[r for r in group if r['arm']==arm] for arm in {r['arm'] for r in group}}
        metrics=sorted({k for r in group for k in r} - {'source','sd','plan','observed','foot','arm','eligible_edges','edges','left_edges','right_edges'})
        for metric in ['edge_fraction']+metrics:
            def series(rr):
                return np.array([r['edges']/r['eligible_edges'] if metric=='edge_fraction' and r['eligible_edges']
                                 else r.get(metric,np.nan) for r in rr])
            v={k:series(rr) for k,rr in data.items()}
            rec=dict(sd=sd,plan=name,observed=geo,foot=foot,metric=metric)
            for k in sorted(v):
                x=v[k]
                rec[k+'_n']=int(np.isfinite(x).sum())
                if rec[k+'_n']: rec[k]=np.nanmean(x)
            x,y=(v['A'],v['B']) if metric=='edge_fraction' else (v['A_matched'],v['B_matched'])
            ok=np.isfinite(x+y)
            delta=(y-x)[ok]
            rec['paired_sources']=len(delta)
            if len(delta):
                rec.update(paired_A=x[ok].mean(),paired_B=y[ok].mean(),change=delta.mean())
                if x[ok].mean()>0: rec['percent_change']=100*delta.mean()/x[ok].mean()
                if len(delta)>=2:
                    sims=rng.choice(delta,(5000,len(delta))).mean(1)
                    rec['CI_low'],rec['CI_high']=np.quantile(sims,[.025,.975])
            if metric=='edge_fraction':
                rec['common_edge_fraction']=rec.get('A_matched')
            summaries.append(rec)
            if sd==1 and geo=='any' and metric in ('horizontal_m_s','speed_m_s','support_horizontal_m_s'): print(rec)
    write(args.out/'summary.csv',summaries)

if __name__=='__main__': main()
