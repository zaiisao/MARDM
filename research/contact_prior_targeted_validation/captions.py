"""Caption provenance and model-relative side targets; no independent labels."""
import re,json
from collections import Counter
import numpy as np
import torch
from research.region_balanced_contact_training.train import data_cache,build,STORE,SEEDS
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import DATA_ROOT,compute_feature_stats,make_batch
from research.region_balanced_contact_training.eval_prior import n,posterior_logs
from utils.motion_process import recover_from_ric
from pathlib import Path
OUT=Path(__file__).parent
SIDE=r'\b(left|right)\b'
def swap(s):
    return re.sub(SIDE,lambda m:'right' if m.group().lower()=='left' else 'left',s,flags=re.I)
def role(s):
    # Conservative, local phrases. Other captions remain ambiguous.
    a=re.search(r'\b(?:balanc\w*|stand\w*|hop\w*) on (?:their |his |her |the )?(left|right) (?:leg|foot)\b',s,re.I)
    b=re.search(r'\b(?:kick\w*|rais\w*|lift\w*) (?:with |up )?(?:their |his |her |the )?(left|right) (?:leg|foot)\b',s,re.I)
    if a and not b:return 'support',a.group(1).lower()
    if b and not a:return 'moving',b.group(1).lower()
    return None,None
def captions(mid):
    p=DATA_ROOT/'texts'/f'{mid}.txt'
    return [x.split('#')[0].strip() for x in p.read_text().splitlines()] if p.exists() else []
def scan():
    ids=(DATA_ROOT/'train.txt').read_text().splitlines(); ids=set(ids)
    counts=Counter();examples=[];errs=[]
    for mid in sorted(x for x in ids if not x.startswith('M')):
        caps=captions(mid);mir='M'+mid;mc=captions(mir) if mir in ids else []
        if not caps:continue
        matching=[c for c in caps if re.search(SIDE,c,re.I) and re.search(r'\b(?:foot|feet|leg|legs)\b',c,re.I)]
        if not matching:continue
        counts['explicit_source']+=1;counts['explicit_captions']+=len(matching)
        if mc:
            counts['paired_sources']+=1
            for c in matching:
                counts['paired_explicit_captions']+=1
                if swap(c).lower() in [x.lower() for x in mc]:counts['exact_swapped_captions']+=1
        roles=[role(c)[0] for c in matching]
        for r in ('support','moving'):
            if r in roles:counts[r+'_sources']+=1
        if len(examples)<12 and mc and any(roles):
            # Check the actual paired world-coordinate reflection, not only text.
            try:
                a=np.load(DATA_ROOT/'new_joint_vecs'/f'{mid}.npy')[:,:67].astype('float32')
                b=np.load(DATA_ROOT/'new_joint_vecs'/f'{mir}.npy')[:,:67].astype('float32')
                if len(a)!=len(b):continue
                wa=recover_from_ric(torch.from_numpy(a)[None],22)[0].numpy()
                wb=recover_from_ric(torch.from_numpy(b)[None],22)[0].numpy()
                perm=[0,2,1,3,5,4,6,8,7,9,11,10,12,14,13,15,17,16,19,18,21,20]
                pred=wa[:,perm].copy();pred[:,:,0]*=-1
                examples.append(dict(id=mid,caption=caps,mirror_caption=mc,
                  reflection_rmse_m=float(np.sqrt(np.mean((pred-wb)**2)))))
            except (FileNotFoundError,ValueError):pass
    return dict(counts=counts,reflection_examples=examples,
      note='All train IDs, unique canonical sources; exact caption swap is case insensitive. Role regex conservative; mirrored reflection measured on first 12 eligible pairs only.')
@torch.no_grad()
def targets():
    d='cuda:0';tr,va=data_cache(d);feat,sd=compute_feature_stats(tr);mean,cov,*_=load_smpl_buffers()
    manifest=json.loads((OUT.parent/'region_balanced_contact_training/training_manifest.json').read_text())
    result={}
    for seed in SEEDS:
        m=build('A',mean,cov,feat,sd,d).eval()
        m.load_state_dict(torch.load(STORE/f'A_stage1_{seed}.pt',map_location=d,weights_only=True))
        out=[]
        for split,ds in [('train',tr),('val',va)]:
            ids=manifest[split+'_ids']
            for j,mid in enumerate(ids):
                cap=ds['caps'][2*j];r,side=role(cap)
                if not r:continue
                a,z,l,s,txt=make_batch(ds,[2*j,2*j+1],d);g=m.smpl_mean[s]
                f,e=m.compatibility(a,z,g,l);i,t=m.contact_prior(txt,g,s,a.shape[1])
                q,*_=posterior_logs(n(i),n(f),n(t+e),l.cpu().numpy())
                L=int(l[0]);ground=(1-q[:,:L,0]).mean(-1);stick=q[:,:L,[1,3,5]].sum(-1).mean(-1)
                si=int(side=='right')
                out.append(dict(split=split,id=mid,caption=cap,role=r,side=side,
                  ground_instructed_minus_other=float(ground[si]-ground[1-si]),
                  stick_instructed_minus_other=float(stick[si]-stick[1-si])))
        result[str(seed)]=out
    return result
if __name__=='__main__':
    torch.set_num_threads(2)
    (OUT/'caption_source_audit.json').write_text(json.dumps(scan(),indent=2)+'\n')
    (OUT/'posterior_side_targets.json').write_text(json.dumps(targets(),indent=2)+'\n')
