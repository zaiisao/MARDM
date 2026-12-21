"""Per-source contour atlases for the corrected and historical objectives."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from research.reconstruction_motion_preservation_diagnostic.common import VARIANTS,PANEL
from research.reconstruction_motion_preservation_diagnostic.landscape import GRID
OUT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    panel=json.loads(PANEL.read_text())['rows'];manifest=[]
    x,y=np.meshgrid(GRID,GRID,indexing='ij')
    for v in ('recorded',)+VARIANTS:
        path=a.out/(v+'.pdf')
        with PdfPages(path) as pdf:
            for i in range(48):
                rr=json.loads((OUT/f'results/landscapes/{v}_{i:03d}.json').read_text())
                bad=np.array([r['unreachable']>0 or r['bone_max_error']>.005 for r in rr]).reshape(x.shape)
                fig,axes=plt.subplots(1,3,figsize=(10,3.4),constrained_layout=True)
                for ax,k in zip(axes,('reconstruction','physical','combined')):
                    z=np.array([r[k] for r in rr]).reshape(x.shape)
                    im=ax.contourf(x,y,z,levels=12,cmap='viridis')
                    fig.colorbar(im,ax=ax,shrink=.75)
                    ax.plot(x[bad],y[bad],'kx',ms=4)
                    ax.plot(1,1,'r.',ms=8);ax.plot(0,0,'o',color='orange',ms=4)
                    ax.axvline(1,color='white',lw=.5);ax.axhline(1,color='white',lw=.5)
                    ok=~bad
                    if ok.any():
                        j=np.unravel_index(np.argmin(np.where(ok,z,np.inf)),z.shape)
                        ax.plot(x[j],y[j],'m*',ms=7)
                    ax.set(title=k,xlabel='root α',ylabel='relative β')
                fig.suptitle(f"{v} · {panel[i]['source']}")
                pdf.savefig(fig);plt.close(fig)
        manifest.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pages=48))
    (OUT/'atlas_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
