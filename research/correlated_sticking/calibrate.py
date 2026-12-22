"""Estimate frozen isotropic horizontal support-position error on training clips."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from models.AE import AE_models
from models.foot_contact.geometry import load_support_geometry,support_point_positions
from physmard_direct_profile import load_artifact
from research.physics_ready_contract.adapter import DATA
from research.physics_ready_contract.calibrate import CACHE
from utils.motion_process import recover_from_ric

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();d=torch.device(a.device);torch.cuda.set_device(d);torch.set_num_threads(2)
    ds=torch.load(CACHE/'train_data.pt',map_location='cpu',weights_only=False)
    # Uniform motion IDs without replacement, one random valid crop per motion.
    rng=np.random.default_rng(3407)
    ids=rng.permutation(len(ds['motions']))
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
    ae=AE_models['AE_Model'](input_width=67).to(d).eval().requires_grad_(False)
    ae.load_state_dict(load_artifact('ae'))
    anatomy=load_support_geometry()
    geom=torch.tensor([anatomy[s]['mean'] for s in ('left','right')],device=d)
    clips=[];keys=[]
    for i in ids:
        mid=ds['motions'][int(i)]['mid']
        raw=np.load(DATA/'new_joint_vecs'/f'{mid}.npy')[:,:67].astype('float32')
        n=min(196,len(raw))//4*4
        if n<8:continue
        start=int(rng.integers(0,len(raw)-n+1))
        clips.append(raw[start:start+n]);keys.append(dict(motion=str(mid),start=start,frames=n))
        if len(clips)==1024:break
    sums={lag:np.zeros(4,dtype=np.float64) for lag in (0,1,2,4,8,16)}
    # Accumulate count, sum(x), sum(x^2), sum(x_t*x_(t+lag)).
    per_axis=np.zeros((2,3),dtype=np.float64)
    for start in range(0,len(clips),32):
        batch=clips[start:start+32];lens=torch.tensor([len(x) for x in batch],device=d)
        raw=torch.zeros(len(batch),196,67,device=d)
        for j,x in enumerate(batch):raw[j,:len(x)]=torch.from_numpy(x).to(d)
        valid=torch.arange(196,device=d)[None]<lens[:,None]
        norm=torch.where(valid[...,None],(raw-mu)/sd,0.)
        z=ae.encode(norm)
        # Native fixed-length decoder input convention, crop valid output.
        dec=F.pad(ae.decode_for_valid_lengths(z,lens//4),(0,0,0,196-int(lens.max()))) * sd + mu
        def points(ric):
            w=recover_from_ric(ric,22)
            b,f=w.shape[:2]
            ankle=w[:,:,[7,8]].transpose(1,2).reshape(b*2,f,3)
            toe=w[:,:,[10,11]].transpose(1,2).reshape(b*2,f,3)
            unit=torch.zeros_like(ankle);unit[...,0]=1
            toe=torch.where(valid.repeat_interleave(2,0)[...,None],toe,ankle+unit)
            return support_point_positions(ankle,toe,geom.repeat(b,1)).reshape(b,2,f,3,3)
        err=(points(dec)-points(raw))[...,[0,2]].cpu().numpy()
        for j,n in enumerate(lens.tolist()):
            e=err[j,:,:n].astype(np.float64) # [foot,time,point,xz]
            for k in range(2):
                v=e[...,k].reshape(-1);per_axis[k]+=[len(v),v.sum(),v@v]
            for lag in sums:
                x=e if lag==0 else e[:,:-lag]
                y=e if lag==0 else e[:,lag:]
                sums[lag]+=[x.size,x.sum(),y.sum(),(x*y).sum()]
    count=per_axis[:,0].sum();mean=per_axis[:,1].sum()/count
    variance=per_axis[:,2].sum()/count-mean**2
    # Pool axis-centered variances to avoid treating a constant bias as noise.
    axis_means=per_axis[:,1]/per_axis[:,0]
    variance=(per_axis[:,2].sum()-(per_axis[:,0]*axis_means**2).sum())/count
    # Lag products centered by pooled scalar mean, reported as descriptive ACF.
    var_pool=per_axis[:,2].sum()/count-mean**2
    acf={str(lag):float((v[3]/v[0]-mean*(v[1]+v[2])/v[0]+mean**2)/var_pool)
         for lag,v in sums.items()}
    result=dict(sigma_position_m=float(np.sqrt(variance)),axis_mean_m=axis_means.tolist(),
        axis_sd_m=np.sqrt(per_axis[:,2]/per_axis[:,0]-axis_means**2).tolist(),
        autocorrelation=acf,clips=len(clips),scalar_count=int(count),seed=3407,
        method='Pooled axis-centered horizontal position error SD, all 3 anatomical support points and both feet; padded AE encode and valid-length decode. ACF uses pooled scalar centering. Sample of distinct training motion IDs, one seeded crop each.',
        clips_manifest=keys)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n')
    print('sigma_position_m',result['sigma_position_m'],'acf',acf,flush=True)
if __name__=='__main__':main()
