"""Record checkpoint provenance and recover source IDs for the cached HumanML splits."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from utils.motion_process import recover_from_ric
from research.region_balanced_contact_training.train import STORE,SEEDS
from research.fixed_geometry_contact.train_and_eval_abc import DATA_ROOT

ROOT=Path(__file__).parent
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def ids_for(split,n):
    ids=(DATA_ROOT/f'{split}.txt').read_text().splitlines()
    np.random.default_rng(12345 if split=='train' else 54321).shuffle(ids)
    out=[]
    for mid in ids:
        vp=DATA_ROOT/'new_joint_vecs'/f'{mid}.npy';tp=DATA_ROOT/'texts'/f'{mid}.txt'
        if not vp.exists() or not tp.exists():continue
        x=np.load(vp)[:,:67].astype(np.float32)
        if not 16<=len(x)<=196 or not np.isfinite(x).all():continue
        w=recover_from_ric(torch.from_numpy(x)[None],22)[0].numpy()
        ok=True
        for a,t in ((7,10),(8,11)):
            diff=w[:,t]-w[:,a];ln=np.linalg.norm(diff,axis=-1)
            if (ln<1e-4).any() or (np.abs(diff[:,1])/np.maximum(ln,1e-6)>.99).any():ok=False
        if not ok:continue
        out.append(mid)
        if len(out)==n:break
    return out

def main():
    torch.set_num_threads(2)
    train,val= torch.load(STORE/'humanml_cache.pt',map_location='cpu',weights_only=False)
    tr=ids_for('train',len(train['lens'])//2);va=ids_for('val',len(val['lens'])//2)
    files=[]
    for seed in SEEDS:
        for arm in 'ABC':
            for stage in (1,2):
                p=STORE/f'{arm}_stage{stage}_{seed}.pt'
                files.append(dict(path=str(p),sha256=sha(p),training=json.loads(p.with_suffix('.json').read_text())))
    changed=float((val['text']-val['text'].roll(-2,0)).norm(dim=-1).gt(1e-4).float().mean())
    out=dict(checkpoints=files,cache=dict(path=str(STORE/'humanml_cache.pt'),sha256=sha(STORE/'humanml_cache.pt')),
      train_ids=tr,val_ids=va,canonical_source_overlap=sorted(set(x.removeprefix('M') for x in tr)&set(x.removeprefix('M') for x in va)),
      deranged_embedding_changed_fraction=changed,device='CUDA RTX A6000',
      pilot='Unmatched C backbone pilot archived under '+str(STORE/'pre_matched_init')+'; excluded from final comparisons.')
    (ROOT/'training_manifest.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
