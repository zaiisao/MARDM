"""Fixed-plan residual compatibility with frozen observation curves."""
import argparse,gzip,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import ndtr

OUT=Path(__file__).resolve().parent
KEYS=('air_height','contact_height','flat_pitch','other_pitch','stick_velocity','slide_velocity','free_velocity')

def targets(sc):
    return dict(air_height=(sc['air_height_mean'],sc['air_height_sd']),
        contact_height=(0.,sc['contact_height_sd']),flat_pitch=(0.,sc['flat_pitch_sd']),
        other_pitch=(sc['other_pitch_mean'],sc['other_pitch_sd']),
        stick_velocity=(0.,sc['stick_speed_sd']),slide_velocity=(0.,sc['slide_speed_sd']),
        free_velocity=(0.,sc['free_speed_sd']))

def source_stats(x,mu,sd):
    z=(x-mu)/sd
    return dict(n=int(z.size),mean=float(x.mean()),variance=float(x.var()),
        standardized_mean=float(z.mean()),standardized_sd=float(z.std()),
        coverage_68=float((np.abs(z)<=1).mean()),coverage_95=float((np.abs(z)<=1.95996398454).mean()),
        tail_3=float((np.abs(z)>3).mean()),nll_per_scalar=float((.5*z*z+math.log(sd*math.sqrt(2*math.pi))).mean()))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plots',action='store_true');a=ap.parse_args()
    dest=OUT/'results/distributions';dest.mkdir(parents=True,exist_ok=True)
    figs=OUT/'figures';figs.mkdir(exist_ok=True)
    for f in sorted((OUT/'results').glob('*_raw.json.gz'))+sorted((OUT/'results').glob('*_ema.json.gz')):
        with gzip.open(f,'rt') as h:meta=json.load(h)
        archive=Path(meta['residual_archive'])
        with np.load(archive) as z:
            ts=targets(meta['scales']);result={}
            fig,axes=plt.subplots(2,4,figsize=(14,7),constrained_layout=True) if a.plots else (None,None)
            for j,key in enumerate(KEYS):
                arrays=[np.asarray(z[k],dtype=float).reshape(-1) for k in z.files if k.endswith('_'+key)]
                if not arrays:continue
                mu,sd=ts[key]
                per={k.split('_')[0]:source_stats(np.asarray(z[k],dtype=float).reshape(-1),mu,sd)
                     for k in z.files if k.endswith('_'+key)}
                x=np.concatenate(arrays);standard=(x-mu)/sd
                rng=np.random.default_rng(3407)
                ss=np.array([v['coverage_95'] for v in per.values()])
                ci=np.quantile(ss[rng.integers(len(ss),size=(10000,len(ss)))].mean(1),[.025,.975])
                result[key]=dict(target_mean=mu,target_sd=sd,pooled=source_stats(x,mu,sd),
                    source_mean_coverage95=float(ss.mean()),source_bootstrap_ci95=ci.tolist(),per_source=per,
                    standardized_quantiles=np.quantile(standard,[.01,.05,.25,.5,.75,.95,.99]).tolist())
                if axes is not None:
                    ax=axes.flat[j];ax.hist(standard,bins=np.linspace(-5,5,61),density=True,alpha=.6)
                    q=np.linspace(-5,5,300);ax.plot(q,np.exp(-q*q/2)/np.sqrt(2*np.pi),'k-')
                    ax.set(title=key,xlabel='standardized residual',ylabel='density',xlim=(-5,5))
            if axes is not None:
                axes.flat[-1].axis('off')
                axes.flat[-1].text(0,.8,'Black: frozen Gaussian target\nHistograms: generated fixed-plan observations\nNot a required generated marginal',fontsize=9)
                fig.suptitle(f.name.removesuffix('.json.gz'))
                fig.savefig(figs/(f.name.removesuffix('.json.gz')+'_distribution.png'),dpi=110);plt.close(fig)
        (dest/(f.name.removesuffix('.json.gz')+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
