"""Read-only raw/EMA shared-objective evaluation on fixed archived plans."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from physmard_direct_profile import load_canonical_profile,generator_trainable_names
from research.physics_ready_contract.adapter import CanonicalAdapter,DATA
from research.physics_ready_contract.calibrate import CACHE
from research.canonical_physics_continuation.evaluate import PANEL,ARCHIVE
from research.canonical_corrected_training.train import STORE,OUT,select_loss

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');a=p.parse_args()
    d=torch.device(a.device);torch.cuda.set_device(d);torch.set_num_threads(2)
    m,ae,teacher,_=load_canonical_profile(device=d);m.encode_text=lambda x:x;m.eval()
    names=generator_trainable_names(m);params=[dict(m.named_parameters())[n] for n in names]
    va=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
    adapter=CanonicalAdapter(va,emb,teacher,ae,mu,sd,d)
    panel=json.loads(PANEL.read_text())['rows'];batches=[]
    for start in range(0,len(panel),4):
        b=list(adapter.batch([r['entry'] for r in panel[start:start+4]],seed_value=90017))
        with np.load(ARCHIVE/f'step_02000_{start:03d}.npz') as f:
            b[4]=torch.as_tensor(f['states'],device=d).long()
        batches.append(tuple(b))
    cfg=json.loads((OUT/'config.json').read_text())
    cal=OUT/'calibration.json'
    coef=json.loads(cal.read_text())['coefficient'] if cal.exists() else cfg['physics_initial']
    paths=sorted(STORE.glob('recon_*.pt'))+sorted(STORE.glob('physics_*.pt'))
    cases=[('initial',None,'raw')]+[(p.stem+'_'+kind,p,kind) for p in paths for kind in ('raw','ema')]
    initial=[v.detach().clone() for v in params]
    for label,path,kind in cases:
        if path is None:
            values=initial
        else:
            ck=torch.load(str(path),map_location='cpu',weights_only=False,mmap=True)
            assert ck['names']==list(names)
            values=ck[kind]
        for p,v in zip(params,values):p.copy_(v)
        rows=[]
        for j,b in enumerate(batches):
            torch.manual_seed(92000+j)
            _,terms=select_loss(m,b,ae,mu,sd,teacher,coef)
            rows.append({k:float(terms[k]) for k in ('reconstruction','height','pitch','velocity','penetration','physical')})
        out=OUT/'results'/f'{label}_fixed_proxy.json'
        out.write_text(json.dumps(dict(coefficient=coef,device=str(d),rows=rows),indent=2,allow_nan=False)+'\n')
        print(label,flush=True)
        if path is not None:del ck,values
if __name__=='__main__':main()
