"""Source-cluster uncertainty for mean, cross-axis correlation and episode age."""
import argparse,json
from pathlib import Path
import numpy as np
from research.empirical_temporal_covariance.fit_windows import cache_episodes
from research.empirical_temporal_covariance.calibrate import split

def main():
    p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    ep,_=cache_episodes(a.dir/'episodes.npz','unused');out={}
    for part in ('fit','validation'):
        subset=[(s,x) for s,x in ep if split(s)==part]
        ids=sorted(set(s.removeprefix('M') for s,_ in subset));ix={s:i for i,s in enumerate(ids)}
        # Per-source sufficient statistics for all positions and each episode third.
        stat=np.zeros((len(ids),4,7))
        for s,x in subset:
            j=ix[s.removeprefix('M')]
            for k,v in enumerate([x]+list(np.array_split(x,3))):
                if len(v)==0:continue
                stat[j,k]+=[len(v),*v.sum(0),*(v*v).sum(0),float((v[:,0]*v[:,1]).sum()),1]
        def calc(t):
            n=t[...,0];mean=t[...,1:3]/n[...,None]
            var=t[...,3:5]/n[...,None]-mean**2
            cross=t[...,5]/n-mean[...,0]*mean[...,1]
            return mean,cross/np.sqrt(var[...,0]*var[...,1])
        mean,corr=calc(stat.sum(0));rng=np.random.default_rng(91019);bm=[];bc=[]
        for _ in range(40):
            t=stat[rng.integers(len(ids),size=(50,len(ids)))].sum(1)
            m,c=calc(t);bm.extend(m);bc.extend(c)
        bm=np.array(bm);bc=np.array(bc);delta=bm[:,3]-bm[:,1]
        out[part]=dict(source_clusters=len(ids),mean_m=mean[0].tolist(),
          mean_ci95=np.quantile(bm[:,0],[.025,.975],axis=0).tolist(),
          axis_correlation=float(corr[0]),axis_correlation_ci95=np.quantile(bc[:,0],[.025,.975]).tolist(),
          last_minus_first_third_mean_m=(mean[3]-mean[1]).tolist(),
          third_difference_ci95=np.quantile(delta,[.025,.975],axis=0).tolist())
    (a.dir/'assumptions.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
