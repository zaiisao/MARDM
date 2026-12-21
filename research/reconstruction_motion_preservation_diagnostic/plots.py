"""Summarize completed source grids and render surfaces and contours."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .landscape import GRID
from .common import OUT

FIELDS=('latent_mse_to_recorded','decoded_mse_to_recorded','native_prediction_intervention',
        'direct_height','direct_pitch','velocity_stick','velocity_slide','velocity_free',
        'direct_physical','encoded_physical','combined_direct','root_speed',
        'foot_ankle_speed','swing_speed','relative_foot_speed','body_speed','sticking_cm_s','drift_cm')

def matrix(rows,key):
    a=np.full((len(GRID),len(GRID)),np.nan)
    for r in rows:
        if r.get(key) is not None:a[GRID.index(r['beta']),GRID.index(r['alpha'])]=r[key]
    return a

def plot(rows,title,path):
    X,Y=np.meshgrid(GRID,GRID)
    for key in FIELDS:
        Z=matrix(rows,key)
        if not np.isfinite(Z).any():continue
        fig=plt.figure(figsize=(10,4));a=fig.add_subplot(121,projection='3d')
        a.plot_surface(X,Y,Z,cmap='viridis',alpha=.88)
        b=fig.add_subplot(122)
        b.contourf(X,Y,Z,levels=16,cmap='viridis');b.contour(X,Y,Z,levels=8,colors='white',linewidths=.4)
        ix=np.unravel_index(np.nanargmin(Z),Z.shape)
        for ax in (b,):
            ax.scatter([1,0,GRID[ix[1]]],[1,0,GRID[ix[0]]],c=['red','orange','magenta'],s=24)
            invalid=matrix(rows,'invalid_fraction') if 'invalid_fraction' in rows[0] else matrix(rows,'invalid')
            if np.isfinite(invalid).any():
                bad=invalid>.05
                ax.scatter(X[bad],Y[bad],marker='x',s=9,c='black',alpha=.65)
            ax.axvline(1,color='white',ls=':',lw=.8,label='constant root')
            ax.axhline(1,color='white',ls='--',lw=.8,label='constant relative')
            ax.annotate('',xy=(.4,.4),xytext=(1,1),arrowprops=dict(arrowstyle='->',color='red'))
            # Local descent of objective at approximately constant normalized movement.
            C=matrix(rows,'body_speed')
            if np.isfinite(C).all() and np.isfinite(Z).all():
                k=GRID.index(1.);dz=np.array([np.gradient(Z,axis=1)[k,k],np.gradient(Z,axis=0)[k,k]])
                dc=np.array([np.gradient(C,axis=1)[k,k],np.gradient(C,axis=0)[k,k]])
                d=-dz+dc*np.dot(dz,dc)/max(np.dot(dc,dc),1e-20)
                if np.linalg.norm(d)>0:
                    d=.28*d/np.linalg.norm(d)
                    ax.annotate('',xy=(1+d[0],1+d[1]),xytext=(1,1),arrowprops=dict(arrowstyle='->',color='cyan'))
            ax.legend(fontsize=6,loc='lower right');ax.set(xlabel='root scale α',ylabel='relative foot scale β')
        a.set(xlabel='α',ylabel='β',zlabel=key)
        fig.suptitle(title+' · '+key+'  (red original, orange stationary, magenta min; cyan body-speed-neutral descent; × invalid)')
        fig.tight_layout();fig.savefig(path/f'{key}.png',dpi=115);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--variants',default='recorded');p.add_argument('--examples',action='store_true')
    a=p.parse_args();res=OUT/'results';fig=OUT/'figures';fig.mkdir(exist_ok=True)
    for v in a.variants.split(','):
        files=sorted(res.glob(v+'_*.json'));data=[json.loads(f.read_text()) for f in files]
        if not data:continue
        aggregate=[];summary=dict(variant=v,sources=len(data),fields={})
        rng=np.random.default_rng(19021)
        for j,alpha in enumerate(GRID):
            for k,beta in enumerate(GRID):
                cells=[d[j*len(GRID)+k] for d in data]
                row=dict(alpha=alpha,beta=beta)
                for key in FIELDS:
                    vals=[r[key] for r in cells if r.get(key) is not None]
                    row[key]=float(np.mean(vals)) if vals else None
                row['invalid_fraction']=float(np.mean([r['invalid'] for r in cells]))
                aggregate.append(row)
        for key in FIELDS:
            # Paired source differences vs original at (1,1).
            dif=[]
            for d in data:
                orig=d[GRID.index(1.)*len(GRID)+GRID.index(1.)].get(key)
                low=d[0].get(key)
                if orig is not None and low is not None:dif.append(low-orig)
            if dif:
                x=np.array(dif);means=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
                summary['fields'][key]=dict(n=len(x),stationary_minus_original=float(x.mean()),
                    ci95=np.quantile(means,[.025,.975]).tolist())
        (res/f'aggregate_{v}.json').write_text(json.dumps(dict(summary=summary,grid=aggregate),indent=2)+'\n')
        dest=fig/v;dest.mkdir(exist_ok=True);plot(aggregate,v,dest)
        if a.examples:
            for i in sorted(set([0,len(data)//2,len(data)-1])):
                sub=dest/f'source_{i:03d}';sub.mkdir(exist_ok=True);plot(data[i],v+' source '+str(i),sub)
if __name__=='__main__':main()
