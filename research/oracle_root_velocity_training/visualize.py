"""Fixed first three panel sources, native and translated, sampled at five frames."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from verification.direct_consolidation.archived_metrics import BONES

def main():
    p=argparse.ArgumentParser();p.add_argument('--examples',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with np.load(a.examples) as f:
        ref=f['reference'];native=f['correct'];lens=f['lengths'];sources=f['sources']
    a.out.mkdir(parents=True,exist_ok=True)
    for j in range(min(3,len(lens))):
        L=int(lens[j]);r=ref[j,:L];n=native[j,:L]
        shift=r[:,0]-n[:,0];shift[:,1]=0;sub=n+shift[:,None]
        origin=r[0,0,[0,2]]
        axis=np.std(r[:,0][:,[0,2]],axis=0).argmax()
        horizontal=(0,2)[axis]
        clouds=[w[:,:,horizontal] for w in (r,n,sub)]
        lo=min(float(x.min()) for x in clouds);hi=max(float(x.max()) for x in clouds)
        mid=(lo+hi)/2;span=max(1.2,(hi-lo)/2+.15)
        fig,axes=plt.subplots(3,5,figsize=(13,7),squeeze=False)
        for row,(label,w) in enumerate([('Recorded',r),('Native',n),('Root substituted',sub)]):
            for col,t in enumerate(np.linspace(0,L-1,5).astype(int)):
                ax=axes[row,col];v=w[t]
                for x,y in BONES:ax.plot(v[[x,y],horizontal],v[[x,y],1],color='steelblue',lw=1.5)
                ax.set_xlim(mid-span,mid+span);ax.set_ylim(-1.2,1.2);ax.set_aspect('equal');ax.axis('off')
                if col==0:ax.set_title(label)
        fig.suptitle(f'Source {sources[j]} · shared world coordinates')
        fig.tight_layout();fig.savefig(a.out/f'source_{sources[j]}.png',dpi=120);plt.close(fig)
if __name__=='__main__':main()
