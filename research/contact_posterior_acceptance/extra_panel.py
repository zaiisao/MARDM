"""Deterministic category-enriched validation panel; selection uses captions only."""
import re,json
import numpy as np
import torch,clip
from pathlib import Path
from research.fixed_geometry_contact.train_and_eval_abc import DATA_ROOT
from research.contact_posterior_acceptance.evaluate import PATTERNS
from utils.motion_process import recover_from_ric
ROOT=Path(__file__).parent
TARGET=('turning_pivoting','sliding_shuffling','single_leg','jumping_landing')
STRICT=r'\b(?:on (?:one|a single|the left|the right|their left|their right) (?:leg|foot)|single[- ]leg|one[- ]leg)\b'
def tags(cap):
    return [k for k,p in PATTERNS.items() if re.search(STRICT if k=='single_leg' else p,cap,re.I)]
def load(train,val):
    manifest=json.loads((ROOT.parent/'region_balanced_contact_training/training_manifest.json').read_text())
    excluded={x.removeprefix('M') for x in (DATA_ROOT/'train.txt').read_text().splitlines()+manifest['val_ids']}
    ids=(DATA_ROOT/'val.txt').read_text().splitlines()
    np.random.default_rng(99021).shuffle(ids)
    selected=[];counts={k:0 for k in TARGET};seen=set(excluded)
    for mid in ids:
        canonical=mid.removeprefix('M')
        if canonical in seen:continue
        tp=DATA_ROOT/'texts'/f'{mid}.txt';vp=DATA_ROOT/'new_joint_vecs'/f'{mid}.npy'
        if not tp.exists() or not vp.exists():continue
        caps=[line.split('#')[0].strip() for line in tp.read_text().splitlines()]
        cap=next((c for c in caps if any(k in tags(c) and counts[k]<12 for k in TARGET)),None)
        if cap is None:continue
        arr=np.load(vp)[:,:67].astype('float32')
        if not 16<=len(arr)<=196 or not np.isfinite(arr).all():continue
        w=recover_from_ric(torch.from_numpy(arr)[None],22)[0].numpy()
        if any((np.linalg.norm(w[:,t]-w[:,a],axis=-1)<1e-4).any() or
            (np.abs((w[:,t]-w[:,a])[:,1])/np.maximum(np.linalg.norm(w[:,t]-w[:,a],axis=-1),1e-6)>.99).any()
            for a,t in ((7,10),(8,11))):continue
        selected.append((mid,cap,w));seen.add(canonical)
        for k in TARGET:
            if k in tags(cap):counts[k]+=1
        if min(counts.values())>=12:break
    enc,_=clip.load('ViT-B/32',device='cuda:0',jit=False);enc.eval()
    caps=[c for _,c,_ in selected]
    with torch.no_grad():
        emb=enc.encode_text(clip.tokenize(caps,truncate=True).to('cuda:0')).float().cpu()
    del enc
    extra=dict(ankles=[],toes=[],lens=[],sides=[],caps=[],text=emb.repeat_interleave(2,0))
    for mid,cap,w in selected:
        for side,(a,t) in enumerate(((7,10),(8,11))):
            extra['ankles'].append(w[:,a].astype('float32'));extra['toes'].append(w[:,t].astype('float32'))
            extra['lens'].append(len(w));extra['sides'].append(side);extra['caps'].append(cap)
    (ROOT/'expanded').mkdir(exist_ok=True)
    (ROOT/'expanded'/'selection.json').write_text(json.dumps(dict(ids=[x[0] for x in selected],captions=caps,
      counts=counts,seed=99021,rule='First valid shuffled val IDs with target caption; canonical train and original val excluded'),indent=2)+'\n')
    return extra,[x[0] for x in selected]
