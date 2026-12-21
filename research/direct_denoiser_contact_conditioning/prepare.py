"""Reuse historical local-warp motion targets with current frozen Arm C paths."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from research.full_dataset_contact_diffusion_recovery.common import *
from research.full_dataset_contact_diffusion_recovery.evaluate import metrics
from models.foot_contact.geometry import support_point_positions
from utils.motion_process import recover_from_ric

HERE=Path(__file__).resolve().parent
def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

STORE=Path('/disk1/jaehoon/direct_denoiser_contact_20261221')
OLD=Path('/disk3/jaehoon/component_repair_loop_20261220')
SPLITS=HERE/'historical_source_manifest.json'
def warp_indices(n,sign,device):
    span=max(32,int(n*.55)//4*4)
    start=((n-span)//8)*4
    idx=torch.arange(n,device=device,dtype=torch.float32)
    u=((idx-start)/(span-1)).clamp(0,1)
    return idx+sign*.12*(span-1)*torch.sin(torch.pi*u).square()

@torch.no_grad()
def prepare(tr,emb,teacher,ae,mu,sd,device):
    STORE.mkdir(parents=True,exist_ok=True)
    dest=STORE/'paired_current.npz'
    if dest.exists() and (HERE/'pair_manifest.json').exists():
        return dict(np.load(dest))
    old=dict(np.load(OLD/'paired_local_train.npz'))
    rows=json.loads(SPLITS.read_text())['splits']['train']
    lookup={str(m['mid']).removeprefix('M'):i for i,m in enumerate(tr['motions'])}
    selected=[rows[int(i)] for i in old['indices']]
    train_sources={str(m['src']).removeprefix('M') for m in tr['motions']}
    keep=[j for j,r in enumerate(selected) if str(r['source_id']).removeprefix('M') in train_sources]
    old={k:v[keep] for k,v in old.items()}
    selected=[selected[j] for j in keep]
    # Historical captions can be encoded with the frozen text encoder of the generator.
    model=generator(device).eval().requires_grad_(False)
    texts=model.encode_text([r['caption'] for r in selected])
    del model
    out={k:[] for k in ('context','targets','mask','geometry','states','lengths','texts','indices')}
    checks=[]
    rng=np.random.default_rng(2026122101)
    sc={k:float(v) for k,v in teacher.scales().items()}
    for start in range(0,len(selected),4):
        rr=selected[start:start+4];b=len(rr)
        lens=torch.tensor(old['lengths'][start:start+b],device=device)
        raw=torch.zeros(b,196,67,device=device)
        for j,r in enumerate(rr):
            length=int(lens[j]);a=r.get('start',0)
            raw[j,:length]=torch.from_numpy(np.load(DATA/'new_joint_vecs'/f"{r['id']}.npy")[a:a+length,:67]).to(device)
        # Verify cached latent normalization/AE against the current checkpoint.
        normalized=(raw-mu)/sd
        normalized=normalized.masked_fill((torch.arange(196,device=device)[None]>=lens[:,None])[...,None],0)
        ref=ae.encode(normalized).transpose(1,2)
        ctx=torch.as_tensor(old['context'][start:start+b],device=device)
        mask=torch.as_tensor(old['mask'][start:start+b],device=device)
        valid=torch.arange(49,device=device)[None]<lens[:,None]//4
        err=float((ctx[valid&~mask]-ref[valid&~mask]).abs().max())
        if err>2e-3:raise RuntimeError(f'Historical AE/context mismatch {err}')
        world=recover_from_ric(raw,22)
        ankles=torch.stack((world[:,:,7],world[:,:,8]),1).reshape(-1,196,3)
        toes=torch.stack((world[:,:,10],world[:,:,11]),1).reshape(-1,196,3)
        side=torch.tensor([0,1]*b,device=device)
        gg=teacher.smpl_mean[side]
        ll=lens.repeat_interleave(2)
        f,e=teacher.compatibility(ankles,toes,gg,ll)
        ini,edge=teacher.contact_prior(texts[start:start+b].repeat_interleave(2,0),gg,side,196)
        q,x,*_=posterior_logs(n(ini),n(f),n(edge+e),ll.cpu().numpy())
        states=torch.as_tensor(sample_posterior(q,x,rng.random((2*b,1,196)))[:,0],device=device).reshape(b,2,196)
        paired=states[:,None].expand(b,2,2,196).clone()
        for j,L in enumerate(lens.tolist()):
            for k,sign in enumerate((-1,1)):
                ix=warp_indices(L,sign,device).round().long().clamp(0,L-1)
                paired[j,k,:,:L]=states[j,:,ix]
        geom=teacher.smpl_mean[side].reshape(b,2,6)
        # Re-screen using current paths and geometry, not historical labels.
        target=torch.as_tensor(old['targets'][start:start+b],device=device)
        def decode(z):
            y=ae.decode_for_valid_lengths(z.transpose(1,2),lens//4)
            return torch.nn.functional.pad(y,(0,0,0,196-y.shape[1]))
        def score(y,st):
            from research.full_dataset_contact_diffusion_recovery.evaluate import metrics
            w=recover_from_ric(y*sd+mu,22)
            return [metrics(w[j,:L],geom[j],st[j,:,:L],sc) for j,L in enumerate(lens.tolist())]
        orig=score((raw-mu)/sd,states)
        scores=[score(decode(target[:,k]),paired[:,k]) for k in range(2)]
        for j,r in enumerate(rr):
            changed=int(((paired[j,0]!=0)!=(paired[j,1]!=0)).sum())
            ok=changed>=4 and orig[j]['stick_cm_s'] is not None
            for s in scores:
                v=s[j];o=orig[j]
                ok=ok and v['stick_cm_s'] is not None and v['stick_cm_s']<=o['stick_cm_s']+max(5,.1*o['stick_cm_s'])
                ok=ok and v['root_travel_m']>=.9*o['root_travel_m'] and v['penetration_cm']<=o['penetration_cm']+1.
            checks.append(dict(source=r['source_id'],accepted=bool(ok),changed=changed,context_max_error=err))
            if ok:
                for key,val in dict(context=ctx[j],targets=target[j],mask=mask[j],geometry=geom[j].reshape(12),
                    states=paired[j],lengths=lens[j],texts=texts[start+j],indices=torch.tensor(int(old['indices'][start+j]))).items():
                    out[key].append(val.cpu().numpy())
        if start%40==0: print('prepare',start,len(selected),flush=True)
    if len(out['indices'])<32:raise RuntimeError('Too few feasible current pairs')
    out={k:np.stack(v) for k,v in out.items()}
    np.savez_compressed(dest,**out)
    dump(HERE/'pair_manifest.json',dict(source_cache=str(OLD/'paired_local_train.npz'),
        source_cache_sha256=sha(OLD/'paired_local_train.npz'),checks=checks,
        accepted_sources=[r['source_id'] for r,c in zip(selected,checks) if c['accepted']],
        targets='Historical local retiming, same frozen AE; current Arm C posterior sampled and warped identically',
        screening='binary state change >=4 frames; decoded sticking <= ref+max(5 cm/s,10%); root travel >=90%; mean penetration <=ref+1 cm'))
    return out
