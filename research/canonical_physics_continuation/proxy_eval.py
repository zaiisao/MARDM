"""Read-only matched proxy diagnostics for preserved raw and EMA milestones."""
import argparse,json,time,os
from pathlib import Path
import numpy as np
import torch
from physmard_direct_profile import load_profile,generator_trainable_names
from research.physics_ready_contract.adapter import Adapter,DATA
from research.physics_ready_contract.calibrate import CACHE
from .train import STORE,OUT,MILESTONES,native,physical,norm,cosine
from .evaluate import PANEL

p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');p.add_argument('--pid',type=int,required=True)
a=p.parse_args();d=torch.device(a.device);torch.cuda.set_device(d);torch.set_num_threads(2)
m,ae,teacher,_=load_profile(device=d);m.encode_text=lambda x:x
names=generator_trainable_names(m);chosen=set(names)
for n,v in m.named_parameters():v.requires_grad_(n in chosen)
named=[(n,v) for n,v in m.named_parameters() if v.requires_grad];params=[v for _,v in named]
m.eval()
va=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
adapter=Adapter(va,emb,teacher,ae,mu,sd,d)
panel=json.loads(PANEL.read_text())['rows']
batches=[]
for start in range(0,len(panel),4):
    b=list(adapter.batch([r['entry'] for r in panel[start:start+4]],seed_value=90017))
    # Fixed archived plan, identical to the native-generation evaluation.
    path=Path('/disk1/jaehoon/direct_only_contact_training_20261222/generation')/f'step_02000_{start:03d}.npz'
    with np.load(path) as f:b[4]=torch.as_tensor(f['states'],device=d).long()
    batches.append(tuple(b))
done=set()
while True:
    for step in MILESTONES:
        path=STORE/f'milestone_{step:05d}.pt'
        if step in done or not path.exists():continue
        ck=torch.load(str(path),map_location='cpu',weights_only=False,mmap=True)
        if ck['names']!=list(names):raise RuntimeError('checkpoint names mismatch')
        for kind in ('raw','ema'):
            with torch.no_grad():
                for v,x in zip(params,ck[kind]):v.copy_(x)
            rows=[]
            for j,b in enumerate(batches):
                torch.manual_seed(92000+j)
                if j==0:
                    nl=native(m,b)
                    ng=torch.autograd.grad(nl,params,allow_unused=True)
                    torch.manual_seed(93000+j)
                    _,pl,met,_=physical(m,b,ae,mu,sd,teacher)
                    pg=torch.autograd.grad(pl,params,allow_unused=True)
                    grad=dict(native_norm=norm(ng),physical_norm=norm(pg),cosine=cosine(ng,pg))
                    del ng,pg
                else:
                    with torch.no_grad():
                        nl=native(m,b);torch.manual_seed(93000+j)
                        _,pl,met,_=physical(m,b,ae,mu,sd,teacher)
                    grad=None
                rows.append(dict(batch=j,native=float(nl.detach()),physical=float(pl.detach()),
                    **{k:float(met[f'contact_{k}_nll_graph'].detach()) for k in ('height','pitch','velocity')},
                    gradient=grad))
            dest=OUT/'results'/f'proxy_{step:05d}_{kind}.json'
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(dict(step=step,kind=kind,
                definition='fixed-plan teacher-forced production full-mask proxy; gradient on first batch',
                batches=rows),indent=2)+'\n');os.replace(tmp,dest)
            print('proxy',step,kind,flush=True)
        del ck;done.add(step)
    if len(done)==len(MILESTONES):break
    try:os.kill(a.pid,0)
    except ProcessLookupError:break
    time.sleep(5)
