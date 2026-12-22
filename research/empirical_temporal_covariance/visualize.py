"""Fixed first two panel sources, matched raw generations and prescribed plans."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter
from verification.direct_consolidation.archived_metrics import BONES
from physmard_direct_profile import sha256

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--figures',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);a.figures.mkdir(parents=True,exist_ok=True)
    dirs=[Path('/disk1/jaehoon/derived_reconstruction_control_20261222/00025_raw_vis'),
          Path('/disk1/jaehoon/derived_nll_25_20261222/00025_raw_vis'),
          Path('/disk1/jaehoon/correlated_sticking_20261222/00025_raw_vis'),
          a.run/'00025_raw_vis']
    labels=['Reconstruction','Original physics','Independent positions','Empirical covariance']
    archives=[]
    for d in dirs:
        with np.load(d/'examples.npz') as f:archives.append({k:f[k] for k in ('correct','lengths','states','sources')})
    assert all(np.array_equal(x['sources'],archives[0]['sources']) for x in archives)
    manifest=[]
    for j in (0,1):
        L=int(archives[0]['lengths'][j]);source=str(archives[0]['sources'][j])
        worlds=[x['correct'][j,:L] for x in archives]
        ref=worlds[0][:,0][:,[0,2]];axis=ref[-1]-ref[0]
        if np.linalg.norm(axis)<1e-6:axis=np.array([1.,0.])
        axis=axis/np.linalg.norm(axis)
        xy=[np.stack(((w[:,:,[0,2]]-w[0,0,[0,2]])@axis,w[:,:,1]),-1) for w in worlds]
        xmax=max(float(x[...,0].max()) for x in xy);xmin=min(float(x[...,0].min()) for x in xy)
        ymax=max(float(x[...,1].max()) for x in xy);ymin=min(-.05,min(float(x[...,1].min()) for x in xy))
        def draw(ax,arm,frame):
            ax.clear();x=xy[arm][frame]
            for u,v in BONES:ax.plot(x[[u,v],0],x[[u,v],1],color='#345d89',lw=1.5)
            for foot,k in enumerate((10,11)):
                state=archives[0]['states'][j,foot,frame]
                ax.scatter(x[k,0],x[k,1],s=14,color=('#db4437' if state%2 else '#279861') if state else '#999999')
            ax.axhline(0,color='black',lw=.6);ax.set(xlim=(xmin-.15,xmax+.15),ylim=(ymin-.03,ymax+.08))
            ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
        fig,axes=plt.subplots(4,4,figsize=(11,8))
        for arm in range(4):
            for col,frame in enumerate(np.linspace(0,L-1,4,dtype=int)):
                draw(axes[arm,col],arm,frame)
                if arm==0:axes[arm,col].set_title(f'Frame {frame}')
                if col==0:axes[arm,col].set_ylabel(labels[arm])
        fig.suptitle(f'Source {source} · horizontal root-direction projection');fig.tight_layout()
        png=a.figures/f'source_{j}.png';fig.savefig(png,dpi=120);plt.close(fig)
        fig,axes=plt.subplots(1,4,figsize=(12,3.4))
        frames=np.unique(np.linspace(0,L-1,min(36,L),dtype=int))
        def update(i):
            for arm,ax in enumerate(axes):
                draw(ax,arm,int(frames[i]));ax.set_title(labels[arm])
            fig.suptitle(f'Source {source} · frame {frames[i]}');fig.tight_layout()
        gif=a.out/f'source_{j}.gif'
        FuncAnimation(fig,update,frames=len(frames),interval=100).save(gif,writer=PillowWriter(fps=8))
        plt.close(fig)
        manifest.append(dict(source=source,selection='first two fixed-panel sources',figure=str(png),
           figure_sha256=sha256(png),animation=str(gif),animation_sha256=sha256(gif)))
    (a.figures/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
