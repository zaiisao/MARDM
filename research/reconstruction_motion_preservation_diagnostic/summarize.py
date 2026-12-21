"""Source-clustered summaries and diagnostic plots. No model evaluation."""
import json,glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from .common import OUT,VARIANTS,LAM
from .landscape import GRID
from .plots import matrix,FIELDS

def load(path):return json.loads(path.read_text())
def stat(values):
    x=np.asarray([v for v in values if v is not None],dtype=float)
    if not len(x):return dict(n=0)
    rng=np.random.default_rng(19021)
    means=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
    return dict(n=len(x),mean=float(x.mean()),ci95=np.quantile(means,[.025,.975]).tolist())

def landscapes():
    out={}
    for v in ('recorded',)+VARIANTS:
        files=sorted((OUT/'results').glob(v+'_*.json'))
        data=[load(f) for f in files];idx=lambda a,b:GRID.index(a)*len(GRID)+GRID.index(b)
        item={}
        for alpha in (0.,.25,.5,.75,1.):
            # beta=1 preserves relative foot movement and bone lengths.
            item[str(alpha)]={}
            for key in ('native_prediction_intervention','latent_mse_to_recorded','direct_physical','combined_direct','root_speed'):
                dif=[d[idx(alpha,1.)][key]-d[idx(1.,1.)][key] for d in data]
                item[str(alpha)][key]=stat(dif)
        minima=[]
        for d in data:
            orig=d[idx(1.,1.)]['combined_direct']
            best=min((r for r in d if not r['invalid']),key=lambda r:r['combined_direct'])
            minima.append(dict(alpha=best['alpha'],beta=best['beta'],delta=best['combined_direct']-orig))
        item['feasible_minimum']=dict(n=len(minima),suppressed_root=sum(r['alpha']<1 for r in minima),
             suppressed_relative=sum(r['beta']<1 for r in minima),delta=stat([r['delta'] for r in minima]))
        out[v]=item
    return out

def directional():
    rows=[load(f) for f in (OUT/'direction_results').glob('*.json')]
    out={}
    for v in VARIANTS:
        out[v]={}
        for t in (5,25,45):
            for mask in (.5,1.):
                selected=[r for r in rows if r['variant']==v and r['timestep']==t and r['native_mask_ratio']==mask]
                group={}
                for loss in ('native','height','pitch','stick','slide','free','combined'):
                    scale=1 if loss in ('native','combined') else LAM
                    group[loss]=dict(parameter_norm=stat([r['losses'][loss]['parameter_norm'] for r in selected]),
                        scaled_metric_change={k:stat([scale*r['losses'][loss]['predicted_metric_change_unit_gradient'][k] for r in selected])
                            for k in ('root','relative','body','stick')})
                if v.endswith('raw'):
                    group['adam']={k:stat([r['losses']['combined']['adam_predicted_metric_change'][k] for r in selected])
                        for k in ('root','relative','body','stick')}
                    group['sgd']={k:stat([r['losses']['combined']['sgd_same_lr_predicted_metric_change'][k] for r in selected])
                        for k in ('root','relative','body','stick')}
                out[v][f't{t}_mask{mask}']=group
    return out

def plots(summary):
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    for metric in ('root','relative','stick'):
        fig,axs=plt.subplots(1,len(VARIANTS),figsize=(18,4),sharey=True)
        for ax,v in zip(axs,VARIANTS):
            for loss in ('native','height','pitch','stick','slide','free','combined'):
                ys=[summary[v][f't{t}_mask1.0'][loss]['scaled_metric_change'][metric]['mean'] for t in (5,25,45)]
                ax.plot([5,25,45],ys,marker='.',label=loss)
            ax.set_title(v);ax.set_xlabel('diffusion timestep');ax.axhline(0,color='black',lw=.5)
            ax.set_yscale('symlog',linthresh=.0001)
        axs[0].set_ylabel('Predicted metric change per unit SGD step')
        axs[-1].legend(fontsize=7,bbox_to_anchor=(1.05,1))
        fig.suptitle('Full native mask · '+metric+' speed² · physical terms weighted by λ')
        fig.tight_layout();fig.savefig(dest/f'directional_{metric}.png',dpi=140,bbox_inches='tight');plt.close(fig)

def pathways():
    out={}
    for v in VARIANTS:
        files=sorted((OUT/'pathway_results').glob(v+'_*.json'))
        out[v]={}
        for f in files:
            case=load(f)
            for r in case['rows']:
                key=f"{r['path']}_t{r['t']}_mask{r['mask']}"
                out[v].setdefault(key,[]).append(r)
        for key,rows in out[v].items():
            out[v][key]={k:stat([r.get(k) for r in rows]) for k in
                ('native_mse','root_speed_m_s','root_travel_m','swing_speed_m_s','body_speed_m_s',
                 'stick_cm_s','stick_episode_drift_cm','contact_event_f1_100ms','event_error_s','height','pitch','velocity')}
    return out

def main():
    d=directional()
    for name,obj in [('landscape_summary',landscapes()),('direction_summary',d),('pathway_summary',pathways())]:
        (OUT/'results'/f'{name}.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    plots(d)
if __name__=='__main__':main()
