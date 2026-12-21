"""Write per-source contour atlases to server storage."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from .common import OUT,VARIANTS
from .landscape import GRID
from .plots import matrix

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for v in ('recorded',)+VARIANTS:
        files=sorted((OUT/'results').glob(v+'_*.json'))
        with PdfPages(a.out/f'{v}.pdf') as pdf:
            for f in files:
                rows=json.loads(f.read_text())
                fig,axes=plt.subplots(2,4,figsize=(15,7))
                for ax,key in zip(axes.flat,('native_prediction_intervention','direct_height','direct_pitch',
                    'velocity_stick','velocity_slide','velocity_free','combined_direct','encoded_physical')):
                    z=matrix(rows,key)
                    if np.isfinite(z).any():
                        im=ax.contourf(GRID,GRID,z,levels=12,cmap='viridis');fig.colorbar(im,ax=ax,shrink=.7)
                    ax.scatter([1,0],[1,0],c=['red','orange'],s=12)
                    ax.axvline(1,ls=':',color='white',lw=.6);ax.axhline(1,ls='--',color='white',lw=.6)
                    ax.set_title(key,fontsize=9);ax.set_xlabel('α');ax.set_ylabel('β')
                fig.suptitle(f"{v} · source {rows[0]['source']} · red original / orange stationary")
                fig.tight_layout();pdf.savefig(fig);plt.close(fig)
        print(v,flush=True)
if __name__=='__main__':main()
