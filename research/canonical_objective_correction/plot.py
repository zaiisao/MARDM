"""Aggregate 3D and contour plots of the matched displacement grids."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.reconstruction_motion_preservation_diagnostic.common import VARIANTS
from research.reconstruction_motion_preservation_diagnostic.landscape import GRID
OUT=Path(__file__).resolve().parent

def main():
    data=json.loads((OUT/'results/summary.json').read_text())['landscapes']
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    keys=('reconstruction','height','pitch','velocity','penetration','combined',
          'historical_reconstruction','historical_physical','historical_combined')
    x,y=np.meshgrid(GRID,GRID,indexing='ij')
    for v in ('recorded',)+VARIANTS:
        for surface in (False,True):
            fig=plt.figure(figsize=(14,12),constrained_layout=True)
            for j,k in enumerate(keys):
                z=np.array([[data[v]['cells'][f'{a},{b}'][k]['mean'] for b in GRID] for a in GRID])
                valid=np.array([[data[v]['cells'][f'{a},{b}']['invalid_count']==0 for b in GRID] for a in GRID])
                minimum=np.unravel_index(np.argmin(np.where(valid,z,np.inf)),z.shape)
                ax=fig.add_subplot(3,3,j+1,projection='3d' if surface else None)
                if surface:
                    ax.plot_surface(x,y,z,cmap='viridis',linewidth=0)
                    ax.scatter([1],[1],[z[4,4]],color='red',s=12)
                    ax.scatter([x[minimum]],[y[minimum]],[z[minimum]],color='magenta',s=18)
                else:
                    im=ax.contourf(x,y,z,levels=16,cmap='viridis')
                    fig.colorbar(im,ax=ax,shrink=.75)
                    ax.plot(1,1,'r.')
                    ax.plot(0,0,'o',color='orange',ms=4)
                    ax.plot(x[minimum],y[minimum],'m*',ms=7)
                    ax.plot(x[~valid],y[~valid],'kx',ms=3)
                    ax.axvline(1,color='white',lw=.6)
                    ax.axhline(1,color='white',lw=.6)
                ax.set(title=k,xlabel='root α',ylabel='relative β')
            fig.suptitle(v+(' · surfaces' if surface else ' · contours'))
            fig.savefig(dest/f'{v}_{"surface" if surface else "contour"}.png',dpi=110)
            plt.close(fig)
if __name__=='__main__':main()
