"""Empirical length-conditioned positional covariances, without stationarity."""
import argparse,json
from pathlib import Path
import numpy as np
from research.empirical_temporal_covariance.calibrate import extract,split,fit,diagnostics
from physmard_direct_profile import sha256

def cache_episodes(path,device):
    if path.exists():
        with np.load(path) as z:
            arr=z['positions'];off=z['offsets'];ids=z['ids'];sources=json.loads(str(z['sources']))
            return [(str(m),arr[a:b]) for m,a,b in zip(ids,off[:-1],off[1:])],sources
    ep,src=extract(device)
    lengths=[len(e) for _,e in ep]
    np.savez_compressed(path,positions=np.concatenate([e for _,e in ep]),
        offsets=np.r_[0,np.cumsum(lengths)],ids=np.array([m for m,_ in ep]),sources=json.dumps(src))
    return ep,src

def covariance_windows(episodes,n):
    # Every window stays within one sticking episode. A separate mean at each
    # window position permits nonstationary reconstruction errors.
    windows=[np.lib.stride_tricks.sliding_window_view(e,(n+1,2))[:,0].reshape(-1,2*(n+1))
             for _,e in episodes if len(e)>=n+1]
    if not windows:return None,0
    count=sum(map(len,windows));dim=2*(n+1)
    sums=np.zeros(dim);cross=np.zeros((dim,dim))
    for w in windows:
        sums+=w.sum(0);cross+=w.T@w
    cov=(cross-np.outer(sums,sums)/count)/max(count-1,1)
    return (cov+cov.T)*.5,count

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    ep,src=cache_episodes(a.out/'episodes.npz',a.device)
    train=[v for v in ep if split(v[0])=='fit'];val=[v for v in ep if split(v[0])=='validation']
    mean,lags,counts,eig,load=fit(train)
    # The stationary lag estimate is diagnostic only; no diagonal loading is
    # applied to the empirical window covariances used for training.
    raw_lags=lags.copy();raw_lags[0]-=np.eye(2)*load
    matrices={};checks=[]
    for n in range(1,196):
        cov,count=covariance_windows(train,n)
        if cov is None:raise RuntimeError(f'unsupported length {n}')
        matrices[str(n)]=cov
        if n in (1,2,4,8,16,32,64,128,195):
            vc,vcnt=covariance_windows(val,n)
            if vc is not None and vcnt>1:
                d=np.kron(np.diff(np.eye(n+1),axis=0)*20,np.eye(2))
                pred=d@cov@d.T;observed=d@vc@d.T
                checks.append(dict(transitions=n,fit_windows=count,validation_windows=vcnt,
                  predicted_trace=float(np.trace(pred)),observed_trace=float(np.trace(observed)),
                  relative_frobenius=float(np.linalg.norm(pred-observed)/np.linalg.norm(observed)),
                  minimum_position_eigenvalue=float(np.linalg.eigvalsh(cov).min())))
    np.savez_compressed(a.out/'window_covariances.npz',**matrices,lag_covariance=raw_lags,lag_counts=counts,mean=mean)
    report=dict(method='Full empirical covariance of all contiguous same-state sticking windows, separately for every supported length. No stationarity or axis independence imposed. Center per window coordinate. No shrinkage; covariance is PSD by construction.',
      split='SHA256 source ID (mirror prefix removed) modulo 5, 0 validation',
      geometry='fixed SMPL geometry, frozen Arm C recorded-motion posterior FFBS, seed 3407',
      sources=src,fit=diagnostics(train,mean,raw_lags),validation=diagnostics(val,mean,raw_lags),
      lag_counts=counts.tolist(),lag_covariance_m2=raw_lags.tolist(),
      rejected_stationary_toeplitz_min_eigenvalue=eig,rejected_stationary_diagonal_loading=load,
      validation_window_checks=checks,covariance_sha256=sha256(a.out/'window_covariances.npz'))
    (a.out/'calibration.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('finished',checks,flush=True)
if __name__=='__main__':main()
