"""Frozen upstream-aligned preflight and single continuation."""
import argparse
import contextlib
import json
import re
import statistics
import subprocess
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from models.MARDM import MARDM
from models.upstream_aligned_objective import native_prediction_regularized
from models.canonical_objective import generation_regularizers
from physmard_direct_profile import load_upstream_aligned_profile, generator_trainable_names, sha256
from research.physics_ready_contract.adapter import CanonicalAdapter, DATA
from research.physics_ready_contract.calibrate import CACHE
from research.physics_ready_contract.historical_sampling import schedule
from research.canonical_physics_continuation.train import norm, atomic
from research.canonical_physics_continuation.evaluate import PANEL, load_semantic
from research.canonical_corrected_training.evaluate import evaluate, compare, read

OUT=Path(__file__).resolve().parent
STORE=Path('/disk1/jaehoon/upstream_aligned_continuation_20261222')
MILESTONES=(25,50,100,250,500,1000)
BRANCH='research/upstream-aligned-restoration'

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def publish(label):
    subprocess.run(['git','add','-f','--','research/upstream_aligned_continuation'],check=True)
    if subprocess.run(['git','diff','--cached','--quiet']).returncode:
        subprocess.run(['git','commit','-m','research: upstream continuation '+label],check=True)
        subprocess.run(['git','push','origin','HEAD:'+BRANCH],check=True)

class Setup:
    def __init__(self,d,coef):
        self.d=d
        torch.cuda.set_device(d);torch.set_num_threads(2)
        torch.manual_seed(3407);np.random.seed(3407)
        self.m,self.ae,self.teacher,self.prior=load_upstream_aligned_profile(coefficient=coef,device=d)
        self.m.encode_text=lambda x:x
        self.names=list(generator_trainable_names(self.m))
        named=dict(self.m.named_parameters());self.params=[named[n] for n in self.names]
        self.mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
        self.sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
        self.emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
        self.tr=torch.load(CACHE/'train_data.pt',map_location='cpu',weights_only=False)
        self.adapter=CanonicalAdapter(self.tr,self.emb,self.teacher,self.ae,self.mu,self.sd,d)
    def prepare(self,items,seed):
        _,l,txt,g,st,raw,lens=self.adapter.batch(items,seed_value=seed,crop=True)
        valid=torch.arange(raw.shape[1],device=self.d)[None]<lens[:,None]
        normalized=torch.where(valid[...,None],(raw-self.mu)/self.sd,0.)
        padded=F.pad(normalized,(0,0,0,196-normalized.shape[1]))
        states=F.pad(st,(0,196-st.shape[-1]))
        with torch.no_grad():z=self.ae.encode(padded)
        return z,l,txt,g,states,lens
    def loss(self,b,coef):
        z,l,txt,g,st,_=b
        return native_prediction_regularized(self.m,z,txt,l,g,st,
            decoder=lambda x:self.ae.decode_for_valid_lengths(x,l),
            mean=self.mu,std=self.sd,scales=self.teacher.scales(),coefficient=coef)
    def mode(self):
        self.m.train();self.m.clip_model.eval();self.ae.eval();self.teacher.eval();self.prior.eval()

def preflight(s):
    s.mode();m=s.m;params=s.params
    batches=schedule(s.tr,2,16)
    order=sorted(range(len(batches)),key=lambda i:np.median([min(b-a,196) for _,_,a,b in batches[i]]))
    chosen=[order[round(i*(len(order)-1)/7)] for i in range(8)]
    b=s.prepare(batches[chosen[0]],13407);z,l,txt,g,st,_=b
    # The original native base method with no geometry or state bypasses both pathways.
    old=m.physics_coefficient;m.physics_coefficient=0.
    torch.manual_seed(910)
    base=MARDM.forward_loss(m,z,txt,l)
    bg=torch.autograd.grad(base,params,allow_unused=True)
    torch.manual_seed(910)
    restored,_=m.forward_loss(z,txt,l)
    rg=torch.autograd.grad(restored,params,allow_unused=True)
    torch.testing.assert_close(base,restored,rtol=0,atol=0)
    for x,y in zip(bg,rg):
        assert (x is None)==(y is None)
        if x is not None:torch.testing.assert_close(x,y,rtol=0,atol=0)
    del bg,rg,base,restored
    m.physics_coefficient=old
    calls=[]
    handle=m.DiffMLPs.net.register_forward_hook(lambda mod,args,out:calls.append(out))
    try:total,terms=s.loss(b,1.)
    finally:handle.remove()
    assert len(calls)==1
    pred=terms['predicted_replicas'].transpose(-1,-2)[:,terms['mask']].reshape_as(calls[0])
    torch.testing.assert_close(pred,calls[0],rtol=0,atol=0)
    pg,=torch.autograd.grad(terms['physical'],calls[0],retain_graph=True)
    assert torch.isfinite(pg).all() and pg.abs().sum()>0
    assert all(not p.requires_grad for mod in (s.ae,s.teacher,s.prior,m.clip_model) for p in mod.parameters())
    # Constant airborne and sliding paths have no velocity penalty or gradient.
    decoded=torch.randn(1,16,67,device=s.d,requires_grad=True)
    geom=g[:1];sc=s.teacher.scales()
    gate={}
    for state in (0,1,2,3,4,5,6):
        ss=torch.full((1,2,16),state,device=s.d,dtype=torch.long)
        v=generation_regularizers(decoded,lengths=torch.tensor([16],device=s.d),mean=s.mu,std=s.sd,
            geometry=geom,states=ss,scales=sc)['velocity']
        grad,=torch.autograd.grad(v,decoded,retain_graph=True)
        gate[str(state)]=float(v.detach())
        if state in (0,2,4,6):assert v==0 and grad.count_nonzero()==0
        else:assert v>0 and grad.abs().sum()>0
    del total,terms,calls,pred,pg,decoded
    rows=[]
    for j,idx in enumerate(chosen):
        b=s.prepare(batches[idx],13407+j)
        total,terms=s.loss(b,1.)
        keys=('reconstruction','height','pitch','velocity','penetration','physical')
        losses={k:float(terms[k].detach()) if k in terms else None for k in keys}
        norms={}
        for k in keys:
            gs=torch.autograd.grad(terms[k],params,retain_graph=True,allow_unused=True)
            assert all(torch.isfinite(x).all() for x in gs if x is not None)
            norms[k]=norm(gs);del gs
        assert all(np.isfinite(v) for v in losses.values())
        rows.append(dict(batch_index=idx,frame_lengths=b[-1].tolist(),losses=losses,
            gradient_norms=norms,ratio=norms['reconstruction']/max(norms['physical'],1e-30)))
        del total,terms,b
        print('calibration',j,rows[-1]['ratio'],flush=True)
    coef=statistics.median(r['ratio'] for r in rows)
    assert np.isfinite(coef) and coef>0
    write(OUT/'preflight.json',dict(coefficient=coef,rows=rows,seed=3407,device=str(s.d),
        gpu=torch.cuda.get_device_name(s.d),native_unconditioned_loss_and_gradient_exact=True,
        single_denoiser_call_and_prediction_identity=True,physical_gradient_finite_nonzero=True,
        frozen_ownership=True,velocity_gate_by_constant_state=gate,
        procedure='median reconstruction/physical gradient norm over 8 length-stratified training batches of 16; native random timestep draws',
        trainable_names=s.names))
    return coef

def train(s,coef,device):
    (OUT/'results').mkdir(parents=True,exist_ok=True)
    assert json.loads((OUT/'preflight.json').read_text())['coefficient']==coef
    STORE.mkdir(parents=True,exist_ok=True)
    if (STORE/'STARTED').exists():raise RuntimeError('Run already started; do not overwrite')
    (STORE/'STARTED').write_text('single frozen continuation\n')
    m=s.m;params=s.params;moving={r['source'] for r in json.loads(PANEL.read_text())['rows']
        if re.search(r'walk|run|jog|jump|hop|slide|shuffle|dance|stroll|turn',r['caption'],re.I)}
    va=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    semantic=load_semantic(device)
    opt=torch.optim.AdamW(params,lr=2e-5,betas=(.9,.99),weight_decay=0.)
    ema=[p.detach().clone() for p in params]
    write(OUT/'config.json',dict(coefficient=coef,objective=m.joint_objective,encoder='native zero-padded 196',
        device=str(device),gpu=torch.cuda.get_device_name(device),lr=2e-5,betas=[.9,.99],weight_decay=0.,
        clip=1.,ema=.999,batch=16,seed=3407,milestones=MILESTONES,moving_sources=sorted(moving),
        gates=dict(warning=.1,severe=.3,sustained=2),storage=str(STORE)))
    @contextlib.contextmanager
    def averaged():
        saved=[p.detach().clone() for p in params]
        try:
            with torch.no_grad():
                for p,v in zip(params,ema):p.copy_(v)
            yield
        finally:
            with torch.no_grad():
                for p,v in zip(params,saved):p.copy_(v)
    def evaluate_step(step):
        paths={}
        for kind in ('raw','ema'):
            dest=OUT/'results'/f'{step:05d}_{kind}.json.gz'
            if step==0 and kind=='ema':
                import shutil
                shutil.copyfile(paths['raw'],dest)
            else:
                with averaged() if kind=='ema' else contextlib.nullcontext():
                    with torch.random.fork_rng(devices=[device.index or 0]):
                        evaluate(m,s.ae,s.teacher,s.emb,s.mu,s.sd,semantic,device,dest,STORE/f'{step:05d}_{kind}_vis')
            paths[kind]=dest
        m.train();m.clip_model.eval()
        return paths
    def save(step):
        path=STORE/f'step_{step:05d}.pt'
        atomic(dict(names=s.names,raw=[p.detach().cpu() for p in params],ema=[v.cpu() for v in ema],
                    step=step,coefficient=coef),path)
        with (OUT/'checkpoints.jsonl').open('a') as f:f.write(json.dumps(dict(path=str(path),sha256=sha256(path),step=step))+'\n')
    with torch.random.fork_rng(devices=[device.index or 0]):
        baseline=evaluate_step(0)
    base=read(baseline['raw'])
    write(OUT/'results'/'baseline.json',dict(sources=len(moving),reference=str(baseline['raw'])))
    publish('baseline')
    batches=schedule(s.tr,2,16);epoch=2;offset=2964;previous=set()
    for step in range(1,1001):
        if offset>=len(batches):epoch+=1;offset=0;batches=schedule(s.tr,epoch,16)
        b=s.prepare(batches[offset],13407+step);offset+=1
        z,l,txt,g,st,_=b
        opt.zero_grad(set_to_none=True)
        # Exact native wrapper, using the same zero-padded native encoder output.
        total,terms=s.loss(b,coef)
        total.backward()
        gn=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_mul_(ema,.999);torch._foreach_add_(ema,[p.detach() for p in params],alpha=.001)
        row=dict(step=step,gradient_norm=float(gn),**{k:float(terms[k].detach()) if k in terms else None for k in
            ('reconstruction','height','pitch','velocity','penetration','physical')})
        with (OUT/'results'/'train_log.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        del b,total,terms
        if step not in MILESTONES:continue
        save(step)
        paths=evaluate_step(step)
        comparisons={kind:dict(all=compare(base,read(path)),moving=compare(base,read(path),moving)) for kind,path in paths.items()}
        flags={k for k in ('root_speed_m_s','swing_speed_m_s') if comparisons['raw']['moving'][k]['ratio']<.9}
        severe=any(comparisons['raw']['moving'][k]['ratio']<.7 for k in flags)
        stop=severe or bool(flags&previous)
        write(OUT/'results'/f'{step:05d}_paired.json',dict(comparisons=comparisons,flags=sorted(flags),severe=severe,stop=stop))
        write(OUT/'outcome.json',dict(step=step,status='stopped_movement' if stop else 'in_progress'))
        publish(f'step {step}')
        print('gate',step,flags,'stop',stop,flush=True)
        if stop:return
        previous=flags
    write(OUT/'outcome.json',dict(step=1000,status='completed'));publish('completed')

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('preflight','train'));p.add_argument('--device',default='cuda:2')
    a=p.parse_args();d=torch.device(a.device)
    if d.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required')
    coef=0. if a.mode=='preflight' else json.loads((OUT/'preflight.json').read_text())['coefficient']
    s=Setup(d,coef)
    if a.mode=='preflight':preflight(s)
    else:train(s,coef,d)
if __name__=='__main__':main()
