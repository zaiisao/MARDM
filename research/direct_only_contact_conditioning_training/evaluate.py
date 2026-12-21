"""Evaluate the newly trained direct-only checkpoints using the original suite."""
import argparse
from pathlib import Path
import torch
from research.direct_denoiser_contact_conditioning import evaluate as ev
from research.direct_denoiser_contact_conditioning.prepare import dump,sha
from research.direct_only_contact_conditioning_training.train import load_model,STORE,HERE

def model_at(step,d):
    if step not in (0,100,500,1000,2000):raise ValueError(step)
    m=load_model(d)
    if step:
        ck=torch.load(STORE/f'projection_{step:05d}.pt',map_location='cpu',weights_only=False)
        m.DiffMLPs.net.contact_embed.weight.data.copy_(ck['weight'])
    return m
def configure():
    STORE.mkdir(parents=True,exist_ok=True)
    ev.HERE=HERE;ev.STORE=STORE;ev.model_at=model_at
@torch.no_grad()
def invariance():
    from research.full_dataset_contact_diffusion_recovery.common import load_frozen,Adapter,seed
    import json
    torch.set_num_threads(2);seed(2026122104);d='cuda:0'
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen(d)
    rows=json.loads((HERE/'panel_manifest.json').read_text())['rows'][:4]
    z,l,txt,g,st,*_=Adapter(va,emb,teacher,ae,mu,sd,d).batch([tuple(r['entry']) for r in rows],seed_value=90017)
    z=z.transpose(1,2);B,T,_=z.shape
    valid=torch.arange(T,device=d)[None]<l[:,None]
    inp=torch.where(valid[...,None],torch.zeros_like(z),z)
    m=model_at(2000,d);pp=ev.plans(st,l)
    t=torch.full((int(valid.sum()),),25,device=d,dtype=torch.long)
    torch.manual_seed(2026122106);noise=torch.randn_like(z[valid])
    xt=m.DiffMLPs.train_diffusion.q_sample(z[valid],t,noise=noise)
    h={};pred={}
    for k,s in pp.items():
        h[k]=m.forward(inp,txt,~valid,contact=m.contact_tokens(g,s,~valid))
        pred[k]=m.DiffMLPs.net(xt,t,c=h[k][valid],s=m.direct_contact(s,~valid)[valid])
    results={}
    for k in ('shifted','side_swapped','slide_swapped'):
        a=float((h[k]-h['correct']).abs().max());b=float((pred[k]-pred['correct']).square().mean().sqrt())
        assert a==0. and b>0.,(k,a,b)
        results[k]=dict(mar_max_abs_difference=a,denoiser_rms_difference=b)
    dump(HERE/'invariance.json',dict(sources=[r['source'] for r in rows],timestep=25,results=results,
         checkpoint=str(STORE/'projection_02000.pt'),sha256=sha(STORE/'projection_02000.pt')))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['invariance','teacher','native'],required=True)
    p.add_argument('--step',type=int,default=2000)
    a=p.parse_args();configure()
    if a.stage=='invariance':invariance()
    else:ev.run(a.step,a.stage)
