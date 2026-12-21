"""Read-only historical eight-batch gradient magnitude calibration."""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import torch

from physmard_direct_profile import (ARTIFACTS, PROFILE, load_profile, sha256,
                                    generator_trainable_names, verify_dependencies)
from models.MARDM import MARDM
from .adapter import Adapter
from .historical_sampling import schedule

CACHE=Path('/disk3/jaehoon/full_dataset_contact_20261221')
OUT=Path(__file__).with_name('calibration.json')


def norm(parameters):
    return sum(float(p.grad.detach().float().square().sum())
               for p in parameters if p.grad is not None)**.5


def clear(parameters):
    for p in parameters:
        p.grad=None


def contract_digest(names):
    payload=dict(profile_sha256=sha256(PROFILE),artifacts=ARTIFACTS,names=list(names),
                 objective='native_feature_mean_mse_plus_sequence_summed_height_pitch_velocity',
                 procedure='historical_eight_evenly_spaced_batches_v1')
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def validate_calibration(path,names):
    data=json.loads(Path(path).read_text())
    if data['contract_sha256']!=contract_digest(names) or data['trainable_names']!=list(names):
        raise RuntimeError('calibration does not match checkpoint, objective or trainable parameters')
    coefficient=float(data['coefficient'])
    if not np.isfinite(coefficient) or coefficient<=0:
        raise RuntimeError('invalid calibrated coefficient')
    return coefficient


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda:2')
    p.add_argument('--output',type=Path,default=OUT)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    device=torch.device(args.device)
    if device.type!='cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this calibration')
    torch.set_num_threads(2)
    verify_dependencies([Path('/disk4/jaehoon/HumanML3D/Mean.npy'),
                         Path('/disk4/jaehoon/HumanML3D/Std.npy'),CACHE/'caption_embs.pt'])
    before={k:sha256(v[0]) for k,v in ARTIFACTS.items()}
    if before!={k:v[2] for k,v in ARTIFACTS.items()}:raise RuntimeError('input hash mismatch')
    model,ae,teacher,_=load_profile(device=device)
    model.encode_text=lambda x:x
    names=generator_trainable_names(model)
    selected=set(names)
    for n,v in model.named_parameters():v.requires_grad_(n in selected)
    model.eval()
    params=[v for v in model.parameters() if v.requires_grad]
    versions={n:p._version for n,p in model.named_parameters()}
    train=torch.load(CACHE/'train_data.pt',map_location='cpu',weights_only=False)
    emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
    data=Path('/disk4/jaehoon/HumanML3D')
    mu=torch.tensor(np.load(data/'Mean.npy')[:67],device=device,dtype=torch.float32)
    sd=torch.tensor(np.load(data/'Std.npy')[:67],device=device,dtype=torch.float32)
    adapter=Adapter(train,emb,teacher,ae,mu,sd,device)
    batches=schedule(train,2,16)
    rows=[]
    for j,offset in enumerate(np.linspace(0,len(batches)-1,8,dtype=int)):
        seed=91000+j
        np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        z,l,txt,g,st,*_=adapter.batch(batches[int(offset)],seed_value=seed,crop=True)
        clear(params)
        native=MARDM.forward_loss(model,z,txt,l,geometry=g,contact_states=st,diffusion_objective='native')
        native.backward()
        ng=norm(params);nv=float(native.detach())
        clear(params)
        _,physical,_,_=model.differentiable_physics_proxy(z,txt,l,
            decoder=lambda x:ae.decode_for_valid_lengths(x,l),mean=mu,std=sd,
            geometry=g,contact_states=st,contact_calibration=teacher.scales())
        physical.backward()
        pg=norm(params)
        row=dict(offset=int(offset),seed=seed,native=nv,physical=float(physical.detach()),
                 native_norm=ng,physical_norm=pg,ratio=ng/pg if pg else None)
        if not pg or not np.isfinite([ng,pg,row['ratio']]).all() or ng<=0:
            raise RuntimeError(f'invalid gradient ratio {row}')
        rows.append(row)
        print(row,flush=True)
        clear(params)
        del native,physical,z,l,txt,g,st
    coef=float(np.median([r['ratio'] for r in rows]))
    if versions!={n:p._version for n,p in model.named_parameters()}:
        raise RuntimeError('model parameter version changed')
    after={k:sha256(v[0]) for k,v in ARTIFACTS.items()}
    if before!=after:raise RuntimeError('checkpoint bytes changed')
    result=dict(coefficient=coef,rows=rows,trainable_names=list(names),
        contract_sha256=contract_digest(names),checkpoint_hashes=after,
        method='Median native/physical generator gradient L2 ratio on eight evenly spaced length-bucketed batches; historical checkpoint schedule epoch 2',
        source='research/physical_likelihood_continuation/calibrate.py at 1194c31',
        device=str(device),gpu=torch.cuda.get_device_name(device),optimizer_steps=0,
        reductions=dict(native='feature mean xstart MSE',physical='sum valid observations per sequence, mean over batch'),
        decoder='frozen AE, valid-length decoding',schedule_seed=3409,epoch=2,source_step=10000,source_offset=2964,batch_size=16)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')

if __name__=='__main__':main()
