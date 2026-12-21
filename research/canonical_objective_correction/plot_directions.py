"""Plot source-level directional effects, including the calibrated coefficient."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from research.canonical_objective_correction.summarize import stats
from research.reconstruction_motion_preservation_diagnostic.common import VARIANTS
OUT=Path(__file__).resolve().parent

def main():
    rows=[json.loads(p.read_text()) for p in (OUT/'results/directions').glob('*.json')]
    fig,axes=plt.subplots(3,2,figsize=(13,11),constrained_layout=True)
    coef=json.loads((OUT/'calibration.json').read_text())['coefficient']
    for ax,metric in zip(axes.flat,('root_speed2','relative_foot_speed2','body_speed2')*2):
        j=list(axes.flat).index(ax)
        variant=('00000_raw','00100_raw','00250_raw')[j%3]
        fraction=.5 if j<3 else 1.
        for key in ('reconstruction','height','pitch','velocity','penetration'):
            ss=[stats([r['terms'][key]['negative_gradient_movement'][metric] *
                    (1 if key=='reconstruction' else coef)
                    for r in rows if r['variant']==variant and r['mask_fraction']==fraction and r['t']==t])
                for t in (5,25,45)]
            m=np.array([s['mean'] for s in ss]);ci=np.array([s['ci95'] for s in ss])
            ax.errorbar([5,25,45],m,yerr=np.stack((m-ci[:,0],ci[:,1]-m)).clip(0),
                        marker='o',capsize=2,label=key)
        ax.set(title=f'{variant}, mask={fraction}: {metric}',xlabel='diffusion timestep',
               ylabel='movement derivative under negative gradient',yscale='symlog')
        ax.axhline(0,color='black',lw=.6)
    axes[0,0].legend(fontsize=8)
    fig.savefig(OUT/'figures/directional_gradients.png',dpi=130);plt.close(fig)
if __name__=='__main__':main()
