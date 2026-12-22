"""Held-out source-cluster uncertainty for the frozen empirical covariance."""
import argparse,json
from pathlib import Path
import numpy as np
from research.empirical_temporal_covariance.fit_windows import cache_episodes
from research.empirical_temporal_covariance.calibrate import split
from physmard_direct_profile import sha256

def main():
    p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    ep,_=cache_episodes(a.dir/'episodes.npz','unused')
    val=[(s,x) for s,x in ep if split(s)=='validation']
    groups=sorted(set(s.removeprefix('M') for s,_ in val))
    index={s:i for i,s in enumerate(groups)};rng=np.random.default_rng(91019)
    draws=rng.integers(len(groups),size=(2000,len(groups)))
    rows=[]
    with np.load(a.dir/'window_covariances.npz') as z:
        for n in (1,2,4,8,16,32,64,128,195):
            dim=2*n
            sums=np.zeros((len(groups),dim));sq=np.zeros(len(groups));count=np.zeros(len(groups))
            for s,e in val:
                if len(e)<n+1:continue
                w=np.lib.stride_tricks.sliding_window_view(e,(n+1,2))[:,0]
                v=np.diff(w,axis=1).reshape(-1,dim)*20
                i=index[s.removeprefix('M')];sums[i]+=v.sum(0);sq[i]+=(v*v).sum();count[i]+=len(v)
            d=np.kron(np.diff(np.eye(n+1),axis=0)*20,np.eye(2))
            pred=float(np.trace(d@z[str(n)]@d.T))
            def trace(c,s,q):return (q-(s*s).sum(-1)/c)/(c-1)
            observed=float(trace(count.sum(),sums.sum(0),sq.sum()))
            bs=[]
            for chunk in np.array_split(draws,40):
                c=count[chunk].sum(1);s=sums[chunk].sum(1);q=sq[chunk].sum(1)
                bs.extend(trace(c,s,q).tolist())
            rows.append(dict(transitions=n,windows=int(count.sum()),predicted_trace=pred,
                observed_trace=observed,observed_source_bootstrap_ci95=np.quantile(bs,[.025,.975]).tolist()))
    (a.dir/'validation_uncertainty.json').write_text(json.dumps(dict(
        method='2000 held-out source-cluster bootstrap draws; mirrored IDs grouped; predicted covariance held fixed',
        source_clusters=len(groups),checks=rows),indent=2)+'\n')
if __name__=='__main__':main()
