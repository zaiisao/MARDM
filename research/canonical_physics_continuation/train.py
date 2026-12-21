"""Single resumable canonical continuation. Smoke state is always disposable."""
import argparse
import contextlib
import gzip
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from models.MARDM import MARDM
from physmard_direct_profile import ROOT, ARTIFACTS, load_profile, generator_trainable_names, sha256, verify_dependencies
from research.physics_ready_contract.contract import read_contract
from research.physics_ready_contract.adapter import Adapter, DATA
from research.physics_ready_contract.calibrate import CACHE
from research.physics_ready_contract.historical_sampling import schedule
from .evaluate import evaluate, load_semantic, PANEL
from utils.motion_process import recover_from_ric

OUT=Path(__file__).resolve().parent
STORE=Path('/disk1/jaehoon/canonical_physics_continuation_20261221')
MILESTONES=(0,100,250,500,1000,3000,5000)

def atomic(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,path)

def write_json(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)

def norm(gs):
    return sum(float(g.detach().float().square().sum()) for g in gs if g is not None)**.5

def cosine(a,b):
    return sum(float((x.detach().float()*y.detach().float()).sum())
        for x,y in zip(a,b) if x is not None and y is not None)/max(norm(a)*norm(b),1e-30)

def native(m,b):
    z,l,txt,g,st,*_=b
    return MARDM.forward_loss(m,z,txt,l,geometry=g,contact_states=st,diffusion_objective='native')

def physical(m,b,ae,mu,sd,teacher,**kw):
    z,l,txt,g,st,*_=b
    return m.differentiable_physics_proxy(z,txt,l,decoder=lambda x:ae.decode_for_valid_lengths(x,l),
        mean=mu,std=sd,geometry=g,contact_states=st,contact_calibration=teacher.scales(),**kw)

@torch.no_grad()
def movement(pred,b,mu,sd):
    _,_,_,g,st,_,lens=b
    w=recover_from_ric(pred*sd+mu,22)
    valid=torch.arange(w.shape[1]-1,device=w.device)[None,:]<(lens-1)[:,None]
    rv=torch.diff(w[:,:,0],dim=1).norm(dim=-1)*20
    fv=torch.diff(w[:,:,[10,11]],dim=1).norm(dim=-1).transpose(1,2)*20
    swing=(st[:,:,1:]==0)&(st[:,:,:-1]==0)&valid[:,None,:]
    return dict(root_m_s=float(rv[valid].mean()),swing_m_s=float(fv[swing].mean()) if swing.any() else None)

@contextlib.contextmanager
def ema_weights(named,ema):
    saved=[p.detach().clone() for _,p in named]
    try:
        with torch.no_grad():
            for (_,p),e in zip(named,ema):p.copy_(e)
        yield
    finally:
        with torch.no_grad():
            for (_,p),v in zip(named,saved):p.copy_(v)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='cuda:2')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--push',action='store_true')
    args=ap.parse_args()
    d=torch.device(args.device)
    if d.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.cuda.set_device(d);torch.set_num_threads(2)
    config=read_contract();coef=config['physics_coefficient']
    verify_dependencies([DATA/'Mean.npy',DATA/'Std.npy',CACHE/'caption_embs.pt'])
    if args.smoke and args.resume:raise ValueError('smoke cannot resume')
    if not args.smoke:
        smoke=OUT/'smoke.json'
        if not smoke.exists() or not json.loads(smoke.read_text())['passed']:
            raise RuntimeError('successful disposable smoke required')
        STORE.mkdir(parents=True,exist_ok=True)
        if (STORE/'STOPPED_MOVEMENT_SUPPRESSION').exists():
            raise RuntimeError('Continuation stopped for confirmed movement suppression; review required before any new authorization')
        if (STORE/'resume.pt').exists() != args.resume:
            raise RuntimeError('use --resume exactly when a saved state exists')
    torch.manual_seed(3407);np.random.seed(3407)
    m,ae,teacher,deployment=load_profile(device=d)
    m.encode_text=lambda x:x
    names=generator_trainable_names(m)
    if list(names)!=config['trainable_names']:raise RuntimeError('parameter policy mismatch')
    for n,p in m.named_parameters():p.requires_grad_(n in set(names))
    named=[(n,p) for n,p in m.named_parameters() if p.requires_grad]
    params=[p for _,p in named]
    opt=torch.optim.AdamW(params,lr=2e-5,betas=(.9,.99),weight_decay=0.)
    ema=[p.detach().clone() for p in params]
    tr=torch.load(CACHE/'train_data.pt',map_location='cpu',weights_only=False)
    va=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
    adapter=Adapter(tr,emb,teacher,ae,mu,sd,d)
    epoch,offset,step=2,2964,0
    monitors=[];pending=None
    if args.resume:
        ck=torch.load(STORE/'resume.pt',map_location='cpu',weights_only=False)
        if ck['names']!=list(names) or ck['coefficient']!=coef:raise RuntimeError('resume contract mismatch')
        with torch.no_grad():
            for (_,p),v,e in zip(named,ck['raw'],ema):p.copy_(v)
            for e,v in zip(ema,ck['ema']):e.copy_(v)
        opt.load_state_dict(ck['optimizer'])
        epoch,offset,step=ck['epoch'],ck['offset'],ck['step']
        monitors=ck['monitors'];pending=ck.get('pending')
        torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state(ck['cuda_rng'],d)
        del ck
    batches=schedule(tr,epoch,16)
    def save(pending=None):
        atomic(dict(names=list(names),coefficient=coef,raw=[p.detach().cpu() for p in params],
          ema=[e.cpu() for e in ema],optimizer=opt.state_dict(),epoch=epoch,offset=offset,step=step,
          rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(d),monitors=monitors,pending=pending),STORE/'resume.pt')
    def update(batch,log):
        opt.zero_grad(set_to_none=True)
        nl=native(m,batch)
        plpred,pl,met,_=physical(m,batch,ae,mu,sd,teacher)
        if not torch.isfinite(nl+coef*pl):raise FloatingPointError('nonfinite loss')
        row={}
        if log:
            ng=torch.autograd.grad(nl,params,retain_graph=True,allow_unused=True)
            pg=torch.autograd.grad(pl,params,retain_graph=True,allow_unused=True)
            row=dict(native=float(nl.detach()),physical=float(pl.detach()),native_norm=norm(ng),
                physical_norm=norm(pg),cosine_native_physical=cosine(ng,pg),
                **{k:float(met[f'contact_{k}_nll_graph'].detach()) for k in ('height','pitch','velocity')},
                **movement(plpred.detach(),batch,mu,sd))
            del ng,pg
        (nl+coef*pl).backward()
        gn=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_mul_(ema,.999);torch._foreach_add_(ema,[p.detach() for p in params],alpha=.001)
        row['gradient_norm']=float(gn)
        return row
    if args.smoke:
        m.train();m.clip_model.eval()
        before=params[-1].detach().clone()
        row=update(adapter.batch(batches[offset],seed_value=13407,crop=True),True)
        changed=any(not torch.equal(x,y) for x,y in [(before,params[-1])])
        if not changed:raise RuntimeError('smoke did not update direct projection')
        write_json(OUT/'smoke.json',dict(passed=True,device=str(d),gpu=torch.cuda.get_device_name(d),
            optimizer_steps=1,disposable=True,coefficient=coef,metrics=row))
        print('smoke passed',row,flush=True)
        return
    semantic=load_semantic(d)
    val=Adapter(va,emb,teacher,ae,mu,sd,d)
    panel=json.loads(PANEL.read_text())['rows'][:8]
    def monitor():
        was=m.training;m.eval()
        with torch.no_grad(),torch.random.fork_rng(devices=[d.index or 0]):
            torch.manual_seed(73019)
            b=val.batch([r['entry'] for r in panel])
            t=torch.full((len(panel),),25,device=d,dtype=torch.long)
            pred,pl,met,_=physical(m,b,ae,mu,sd,teacher,sequence_t=t)
            row=dict(step=step,physical=float(pl),**movement(pred,b,mu,sd))
        m.train(was);m.clip_model.eval()
        monitors.append(row)
        print('monitor',row,flush=True)
        return row
    def milestone():
        m.eval()
        for kind in ('raw','ema'):
            ctx=ema_weights(named,ema) if kind=='ema' else contextlib.nullcontext()
            with ctx:
                dest=OUT/'results'/f'step_{step:05d}_{kind}.json.gz'
                if not dest.exists():
                    evaluate(m,ae,teacher,emb,mu,sd,semantic,d,dest,STORE/f'vis_{step:05d}_{kind}')
        m.train();m.clip_model.eval()
    def publish():
        if not args.push:return
        paths=['research/canonical_physics_continuation','ISSUE_REGISTER.md']
        files=[str(p.relative_to(ROOT)) for p in (OUT/'results').glob('*') if p.is_file() and p.suffix in ('.json','.gz','.jsonl')]
        subprocess.run(['git','add','--',str(OUT/'train.py'),'ISSUE_REGISTER.md'],cwd=ROOT,check=True)
        subprocess.run(['git','add','-f','--']+files,cwd=ROOT,check=True)
        diff=subprocess.run(['git','diff','--cached','--quiet'],cwd=ROOT)
        if diff.returncode:
            subprocess.run(['git','commit','-m',f'research: canonical physics milestone {step}'],cwd=ROOT,check=True)
            subprocess.run(['git','push','origin','HEAD:research/physmard-physics-ready-direct'],cwd=ROOT,check=True)
    (OUT/'results').mkdir(exist_ok=True)
    if pending is not None:
        milestone();save();publish()
    elif step==0:
        monitor();save(pending=0);milestone();save();publish()
    m.train();m.clip_model.eval()
    while step<5000:
        if offset>=len(batches):
            epoch+=1;offset=0;batches=schedule(tr,epoch,16)
        b=adapter.batch(batches[offset],seed_value=13407+step,crop=True)
        row=update(b,step%100==0)
        step+=1;offset+=1
        if (step-1)%100==0:
            row.update(step=step,coefficient=coef)
            with (OUT/'results'/'train_log.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print('update',step,row,flush=True)
        del b
        stop=False
        if step%250==0:
            current=monitor()
            base=monitors[0];last=monitors[-2:]
            stop=len(last)==2 and all(any(r[k] is not None and base[k] is not None and
                r[k]<.5*base[k] for k in ('root_m_s','swing_m_s')) for r in last)
            if stop:print('hard stop: sustained proxy movement collapse',flush=True)
        if step in MILESTONES or stop:
            save(pending=step)
            milestone()
            # Screen actual generated movement on moving sources against step zero.
            import re
            rows=json.load(gzip.open(OUT/'results'/f'step_{step:05d}_raw.json.gz','rt'))['rows']
            baseline=json.load(gzip.open(OUT/'results'/'step_00000_raw.json.gz','rt'))['rows']
            moving={r['source'] for r in json.loads(PANEL.read_text())['rows']
                if re.search(r'walk|run|jog|jump|hop|slide|shuffle|dance|stroll|turn',r['caption'],re.I)}
            def avg(rs,k):
                vals=[r[k] for r in rs if r['mode']=='correct' and r['source'] in moving and r.get(k) is not None]
                return float(np.mean(vals)) if vals else None
            flags={}
            for k in ('root_speed_m_s','swing_speed_m_s'):
                a=avg(baseline,k);v=avg(rows,k)
                if a and v is not None and v<.9*a:flags[k]=dict(baseline=a,current=v)
            write_json(OUT/'results'/f'movement_{step:05d}.json',dict(step=step,warning_10_percent=flags))
            # Confirmation requires sustained moving-example reduction, or hard proxy stop.
            prev=sorted((OUT/'results').glob('movement_*.json'))
            if flags:
                print('IMMEDIATE MOVEMENT REVIEW',flags,flush=True)
                if len(prev)>1:
                    previous=json.loads(prev[-2].read_text())['warning_10_percent']
                    if set(flags)&set(previous):
                        stop=True;print('confirmed sustained movement suppression',flush=True)
            save();publish()
            if stop:break
    print('finished',step,flush=True)

if __name__=='__main__':main()
