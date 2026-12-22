"""Fit stationary multivariate lag covariance on recorded sticking episodes."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from models.AE import AE_models
from models.foot_contact.frozen_armc import FrozenArmC
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,classify_contact_transitions,STICK
from models.empirical_sticking import lag_matrix
from physmard_direct_profile import load_artifact,checked_load,sha256
from research.physics_ready_contract.adapter import CanonicalAdapter,DATA
from research.physics_ready_contract.calibrate import CACHE
from utils.motion_process import recover_from_ric

ROOT=Path(__file__).resolve().parent
def split(mid):
    source=str(mid).removeprefix('M')
    return 'validation' if int(hashlib.sha256(source.encode()).hexdigest()[:8],16)%5==0 else 'fit'

@torch.no_grad()
def extract(device):
    d=torch.device(device);torch.cuda.set_device(d);torch.set_num_threads(2)
    ds=torch.load(CACHE/'train_data.pt',map_location='cpu',weights_only=False)
    emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
    ae=AE_models['AE_Model'](input_width=67).to(d).eval().requires_grad_(False)
    ae.load_state_dict(load_artifact('ae'))
    teacher=FrozenArmC().to(d).eval().requires_grad_(False)
    checked_load(teacher,load_artifact('teacher'))
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
    adapter=CanonicalAdapter(ds,emb,teacher,ae,mu,sd,d)
    mids={str(m['mid']):i for i,m in enumerate(ds['motions'])}
    captions={}
    for i,pairs in enumerate(ds['pairs']):
        if pairs:captions[i]=pairs[0][0]
    manifest=json.loads((ROOT.parent/'correlated_sticking/calibration.json').read_text())['clips_manifest']
    episodes=[];sources=[]
    for start in range(0,len(manifest),16):
        batch=manifest[start:start+16];items=[]
        for r in batch:
            i=mids[r['motion']];items.append((i,captions[i],r['start'],r['start']+r['frames']))
        _,_,_,g,states,raw,lens=adapter.batch(items,seed_value=3407,crop=False)
        valid=torch.arange(raw.shape[1],device=d)[None]<lens[:,None]
        norm=torch.where(valid[...,None],(raw-mu)/sd,0.)
        norm=F.pad(norm,(0,0,0,196-norm.shape[1]))
        z=ae.encode(norm)
        dec=ae.decode_for_valid_lengths(z,lens//4)
        raw=F.pad(raw,(0,0,0,dec.shape[1]-raw.shape[1]))
        valid=torch.arange(dec.shape[1],device=d)[None]<lens[:,None]
        states=F.pad(states,(0,dec.shape[1]-states.shape[-1]))
        def points(x):
            w=recover_from_ric(x,22);b,f=w.shape[:2]
            a=w[:,:,[7,8]].transpose(1,2).reshape(b*2,f,3)
            t=w[:,:,[10,11]].transpose(1,2).reshape(b*2,f,3)
            unit=torch.zeros_like(a);unit[...,0]=1
            t=torch.where(valid.repeat_interleave(2,0)[...,None],t,a+unit)
            pts=support_point_positions(a,t,g.reshape(b*2,6)).reshape(b,2,f,3,3)
            ix=support_indices(states)[...,None,None].expand(-1,-1,-1,1,3)
            return pts.gather(3,ix).squeeze(3)[...,[0,2]]
        err=(points(dec*sd+mu)-points(raw)).cpu().numpy()
        st=states.cpu()
        stick=(classify_contact_transitions(st[...,:-1],st[...,1:])==STICK).numpy()
        for j,L in enumerate(lens.tolist()):
            mid=batch[j]['motion'];sources.append(dict(motion=mid,split=split(mid),frames=L))
            for foot in range(2):
                m=stick[j,foot,:L-1]
                changes=np.diff(np.pad(m.astype(np.int8),(1,1)))
                for lo,hi in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
                    # STICK always retains the same support region and state.
                    episodes.append((mid,err[j,foot,lo:hi+1].astype(np.float64)))
        if start%160==0:print('extracted',start+len(batch),flush=True)
    return episodes,sources

def fit(episodes,maxlen=196):
    x=np.concatenate([e for _,e in episodes]);mean=x.mean(0)
    sums=np.zeros((maxlen,2,2));counts=np.zeros(maxlen,dtype=np.int64)
    for _,e in episodes:
        e=e-mean;n=len(e)
        for lag in range(n):
            sums[lag]+=e[:n-lag].T@e[lag:];counts[lag]+=n-lag
    lags=sums/np.maximum(counts[:,None,None],1)
    raw=lag_matrix(lags,maxlen)
    eig=float(np.linalg.eigvalsh(raw).min())
    # A single diagonal loading preserves stationarity and cross-axis blocks.
    load=max(0.,-eig)+np.finfo(float).eps*max(float(np.trace(raw)/len(raw)),1e-12)*len(raw)
    lags[0]+=np.eye(2)*load
    return mean,lags,counts,eig,load

def diagnostics(episodes,mean,lags):
    lengths=np.array([len(e) for _,e in episodes])
    x=np.concatenate([e for _,e in episodes])
    thirds=[np.concatenate([np.array_split(e,3)[k] for _,e in episodes if len(e)>=3]) for k in range(3)]
    rows=[]
    # Use identical fixed-length windows for the covariance identity.
    for n in (1,2,4,8,16,32,64):
        windows=[e[:n+1] for _,e in episodes if len(e)>=n+1]
        if len(windows)<3:continue
        p=np.stack(windows).reshape(len(windows),-1)
        dv=np.diff(p.reshape(-1,n+1,2),axis=1).reshape(len(p),-1)*20
        d=np.kron(np.diff(np.eye(n+1),axis=0)*20,np.eye(2))
        direct=np.cov(dv,rowvar=False)
        identity=d@np.cov(p,rowvar=False)@d.T
        predicted=d@lag_matrix(lags,n+1)@d.T
        rows.append(dict(transitions=n,windows=len(p),
            identity_max_abs=float(np.max(np.abs(direct-identity))),
            relative_frobenius=float(np.linalg.norm(predicted-direct)/np.linalg.norm(direct)),
            predicted_trace=float(np.trace(predicted)),observed_trace=float(np.trace(direct))))
    return dict(episodes=len(episodes),sources=len(set(m for m,_ in episodes)),
        positions=len(x),mean_m=x.mean(0).tolist(),covariance_m2=np.cov(x,rowvar=False).tolist(),
        axis_correlation=float(np.corrcoef(x.T)[0,1]),
        length_quantiles_frames=np.quantile(lengths,[0,.25,.5,.75,.9,.99,1]).tolist(),
        length_histogram={str(n):int((lengths==n).sum()) for n in np.unique(lengths)},
        episode_third_means_m=[v.mean(0).tolist() for v in thirds],
        episode_third_covariances_m2=[np.cov(v,rowvar=False).tolist() for v in thirds],
        velocity_checks=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    episodes,sources=extract(a.device)
    fit_ep=[v for v in episodes if split(v[0])=='fit']
    val_ep=[v for v in episodes if split(v[0])=='validation']
    mean,lags,counts,eig,load=fit(fit_ep)
    np.savez_compressed(a.out/'covariance.npz',lags=lags,mean=mean,counts=counts)
    report=dict(method='Pooled centered multivariate lag covariance, pair-count denominator, within same-state sticking episodes; Toeplitz diagonal loading to PSD over 196 frames. No AR model. Split by hashed source ID including mirrors.',
        geometry='frozen SMPL mean, recorded-motion Arm C posterior FFBS paths, fixed seed 3407',
        normalization='NLL uses historical independent-normalizer offset; full Gaussian available in implementation',
        sources=sources,fit=diagnostics(fit_ep,mean,lags),validation=diagnostics(val_ep,mean,lags),
        lag_pair_counts=counts.tolist(),lag_covariance_m2=lags.tolist(),
        minimum_eigenvalue_before=eig,diagonal_loading_m2=load,
        minimum_eigenvalue_after=float(np.linalg.eigvalsh(lag_matrix(lags,196)).min()),
        covariance_sha256=sha256(a.out/'covariance.npz'),device=str(a.device))
    (a.out/'calibration.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('calibration complete',eig,load,flush=True)
if __name__=='__main__':main()
