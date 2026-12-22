"""Fit a fixed horizontal root-velocity covariance on paired training AE errors."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from models.AE import AE_models
from models.root_velocity_oracle import root_velocity
from physmard_direct_profile import load_artifact
from research.physics_ready_contract.adapter import DATA
from research.physics_ready_contract.calibrate import CACHE
from utils.motion_process import recover_from_ric

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda:2');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();d=torch.device(a.device);torch.cuda.set_device(d);torch.set_num_threads(2)
    ds=torch.load(CACHE/'train_data.pt',map_location='cpu',weights_only=False)
    rng=np.random.default_rng(3407)
    ids=rng.permutation(len(ds['motions']))
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
    ae=AE_models['AE_Model'](input_width=67).to(d).eval().requires_grad_(False)
    ae.load_state_dict(load_artifact('ae'))
    clips=[];manifest=[];seen=set()
    for i in ids:
        mid=str(ds['motions'][int(i)]['mid'])
        if mid in seen:continue
        raw=np.load(DATA/'new_joint_vecs'/f'{mid}.npy')[:,:67].astype('float32')
        n=min(196,len(raw))//4*4
        if n<8:continue
        seen.add(mid);start=int(rng.integers(0,len(raw)-n+1))
        clips.append(raw[start:start+n]);manifest.append(dict(motion=mid,start=start,frames=n))
        if len(clips)==1152:break
    assert len(clips)==1152
    errors=[];speeds=[]
    for start in range(0,len(clips),32):
        batch=clips[start:start+32];lens=torch.tensor([len(x) for x in batch],device=d)
        raw=torch.zeros(len(batch),196,67,device=d)
        for j,x in enumerate(batch):raw[j,:len(x)]=torch.from_numpy(x).to(d)
        valid=torch.arange(196,device=d)[None]<lens[:,None]
        norm=torch.where(valid[...,None],(raw-mu)/sd,0.)
        z=ae.encode(norm)
        dec=ae.decode_for_valid_lengths(z,lens//4)*sd+mu
        gt=root_velocity(recover_from_ric(raw[:,:dec.shape[1]],22))
        pv=root_velocity(recover_from_ric(dec,22))
        for j,n in enumerate(lens.tolist()):
            errors.append((pv-gt)[j,1:n].cpu().double().numpy())
            speeds.append(gt[j,1:n].norm(dim=-1).cpu().double().numpy())
    train=np.concatenate(errors[:1024]);cov=np.cov(train.T);mean=train.mean(0)
    eig=np.linalg.eigvalsh(cov)
    if not np.all(eig>0):raise RuntimeError(f'Non-positive covariance eigenvalues: {eig}')
    invchol=np.linalg.cholesky(cov)
    bounds=np.array([0,.1,.3,.6,1.,2.,np.inf])
    def stats(es,vs):
        x=np.concatenate(es);v=np.concatenate(vs)
        white=np.linalg.solve(invchol,x.T).T
        ac={}
        for lag in (1,2,4,8,16):
            pairs=[(e[:-lag]-mean,e[lag:]-mean) for e in es if len(e)>lag]
            u=np.concatenate([p[0] for p in pairs]);w=np.concatenate([p[1] for p in pairs])
            ac[str(lag)]=(np.mean(u*w,axis=0)/np.diag(cov)).tolist()
        bins={}
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            y=x[(v>=lo)&(v<hi)]
            if len(y):bins[f'{lo:g}-{hi:g}']=dict(n=len(y),mean=y.mean(0).tolist(),
                rms=np.sqrt((y*y).sum(-1).mean()).item())
        return dict(frames=len(x),mean=x.mean(0).tolist(),covariance=np.cov(x.T).tolist(),
            sd=x.std(0,ddof=1).tolist(),quantiles=np.quantile(x,[.01,.05,.5,.95,.99],axis=0).tolist(),
            whitened_mean=white.mean(0).tolist(),whitened_sd=white.std(0).tolist(),
            mahalanobis_95_coverage=float((white.square().sum(-1)<=5.991464547).mean()) if hasattr(white,'square') else float(((white**2).sum(-1)<=5.991464547).mean()),
            autocorrelation=ac,speed_bins=bins)
    result=dict(seed=3407,device=str(d),dt=.05,fit_clips=1024,heldout_clips=128,
        mean=mean.tolist(),covariance=cov.tolist(),eigenvalues=eig.tolist(),condition_number=float(eig[-1]/eig[0]),
        convention='Centered empirical covariance, zero target mean; all valid destination-indexed root velocities in m/s. Heldout uses disjoint training motion IDs.',
        fit=stats(errors[:1024],speeds[:1024]),heldout=stats(errors[1024:],speeds[1024:]),manifest=manifest)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('covariance',cov,'eigenvalues',eig,'heldout coverage',result['heldout']['mahalanobis_95_coverage'],flush=True)
if __name__=='__main__':main()
