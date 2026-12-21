"""Sequential corrected-objective training with native-generation stopping gates."""
import argparse,contextlib,gzip,json,os,re,statistics,subprocess
from pathlib import Path
import numpy as np
import torch
from physmard_direct_profile import load_canonical_profile,generator_trainable_names,sha256
from research.physics_ready_contract.adapter import CanonicalAdapter,DATA
from research.physics_ready_contract.calibrate import CACHE
from research.physics_ready_contract.historical_sampling import schedule
from research.canonical_physics_continuation.train import norm,cosine,atomic,write_json
from research.canonical_physics_continuation.evaluate import PANEL,load_semantic
from research.canonical_objective_correction.calibrate import movement,dot
from .evaluate import evaluate,compare,read

OUT=Path(__file__).resolve().parent
STORE=Path('/disk1/jaehoon/canonical_corrected_training_20261221')
PHASE1=(0,50,100,250)
PHASE2=(25,50,100,250,500,1000)
INITIAL_COEF=0.00012855339414233533

def select_loss(m,b,ae,mu,sd,teacher,coef):
    assert m.joint_objective=='shared_prediction_regularized'
    z,l,txt,g,st,*_=b
    return m.canonical_shared_loss(z,txt,l,g,st,decoder=lambda x:ae.decode_for_valid_lengths(x,l),
        mean=mu,std=sd,scales=teacher.scales(),coefficient=coef)

@contextlib.contextmanager
def use_ema(params,ema):
    saved=[p.detach().clone() for p in params]
    try:
        with torch.no_grad():
            for p,e in zip(params,ema):p.copy_(e)
        yield
    finally:
        with torch.no_grad():
            for p,v in zip(params,saved):p.copy_(v)

def calibrate(m,params,adapter,batches,ae,mu,sd,teacher,d):
    was=m.training;m.train();m.clip_model.eval()
    order=sorted(range(len(batches)),key=lambda i:np.median([min(b-a,196) for _,_,a,b in batches[i]]))
    rows=[]
    with torch.random.fork_rng(devices=[d.index or 0]):
        torch.manual_seed(3407)
        for j,idx in enumerate(order[round(i*(len(order)-1)/7)] for i in range(8)):
            b=adapter.batch(batches[idx],seed_value=13407+j,crop=True)
            steps=m.DiffMLPs.train_diffusion.num_timesteps
            t=torch.randint(j*steps//8,(j+1)*steps//8,(len(b[1]),),device=d)
            z,l,txt,g,st,*_=b
            _,terms=m.canonical_shared_loss(z,txt,l,g,st,decoder=lambda x:ae.decode_for_valid_lengths(x,l),
                mean=mu,std=sd,scales=teacher.scales(),coefficient=1.,sequence_t=t)
            ng=torch.autograd.grad(terms['reconstruction'],params,retain_graph=True,allow_unused=True)
            pg=torch.autograd.grad(terms['physical'],params,allow_unused=True)
            rows.append(dict(batch_index=idx,lengths=b[6].tolist(),timesteps=t.tolist(),
                native_norm=norm(ng),physical_norm=norm(pg),ratio=norm(ng)/max(norm(pg),1e-30)))
    m.train(was);m.clip_model.eval()
    measured=statistics.median(r['ratio'] for r in rows)
    # Predeclared scale compatibility criterion, no loss-weight sweep.
    coef=INITIAL_COEF if .5<=measured/INITIAL_COEF<=2 else measured
    return dict(rows=rows,original=INITIAL_COEF,measured=measured,coefficient=coef,
                policy='retain original within factor two, otherwise use measured median',optimizer_steps=0)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2')
    ap.add_argument('--push',action='store_true');args=ap.parse_args()
    d=torch.device(args.device)
    if d.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.cuda.set_device(d);torch.set_num_threads(2);torch.manual_seed(3407);np.random.seed(3407)
    STORE.mkdir(parents=True,exist_ok=True);(OUT/'results').mkdir(exist_ok=True)
    if (STORE/'RUN_STARTED').exists():raise RuntimeError('Run already exists; inspect saved milestones before restarting')
    (STORE/'RUN_STARTED').write_text('Sequential corrected training. Checkpoints are immutable.\n')
    m,ae,teacher,deployment=load_canonical_profile(device=d);m.encode_text=lambda x:x
    names=generator_trainable_names(m);params=[dict(m.named_parameters())[n] for n in names]
    assert all(p.requires_grad for p in params) and m.joint_objective=='shared_prediction_regularized'
    tr=torch.load(CACHE/'train_data.pt',map_location='cpu',weights_only=False)
    va=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    emb=torch.load(CACHE/'caption_embs.pt',map_location='cpu',weights_only=False)['text_embs_fp16']
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],device=d,dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],device=d,dtype=torch.float32)
    adapter=CanonicalAdapter(tr,emb,teacher,ae,mu,sd,d)
    assert adapter.corrected and adapter.ae is ae
    semantic=load_semantic(d)
    panel=json.loads(PANEL.read_text())['rows']
    moving={r['source'] for r in panel if re.search(r'walk|run|jog|jump|hop|slide|shuffle|dance|stroll|turn',r['caption'],re.I)}
    config=dict(initialization='load_canonical_profile: direct-only step 2000 projection + original step 10000 EMA',
        objective=m.joint_objective,adapter=type(adapter).__name__,device=str(d),gpu=torch.cuda.get_device_name(d),
        optimizer='AdamW',lr=2e-5,betas=[.9,.99],weight_decay=0.,clip=1.,ema=.999,
        phase1=[0,50,100,250],phase2=list(PHASE2),phase1_extension='only if validation reconstruction > 1.05 initial and movement healthy',
        physics_initial=INITIAL_COEF,moving_sources=sorted(moving),
        gates=dict(warning=.10,severe=.30,sustained=2,physics_stick_reduction=.20,
                   f1_drop=.05,timing_increase_s=.05,penetration_increase_cm=.1,text_drop=.02),
        seed=3407,checkpoint_storage=str(STORE),trainable_names=list(names))
    write_json(OUT/'config.json',config)
    def publish(label):
        if not args.push:return
        subprocess.run(['git','add','-f','--','research/canonical_corrected_training','ISSUE_REGISTER.md'],check=True)
        if subprocess.run(['git','diff','--cached','--quiet']).returncode:
            subprocess.run(['git','commit','-m',f'research: corrected training {label}'],check=True)
            subprocess.run(['git','push','origin','HEAD:research/physmard-physics-ready-direct'],check=True)
    def checkpoint(phase,step,ema,opt,coef):
        path=STORE/f'{phase}_{step:05d}.pt'
        if path.exists():raise RuntimeError(f'checkpoint already exists: {path}')
        atomic(dict(names=list(names),raw=[p.detach().cpu() for p in params],
                    ema=[e.cpu() for e in ema],phase=phase,step=step,coefficient=coef),path)
        atomic(dict(checkpoint=str(path),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(d)),STORE/'latest_optimizer.pt')
        manifest=dict(path=str(path),sha256=sha256(path),phase=phase,step=step,coefficient=coef)
        with (OUT/'checkpoints.jsonl').open('a') as f:f.write(json.dumps(manifest)+'\n')
    def milestone(phase,step,ema):
        dests={}
        m.eval()
        for kind in ('raw','ema'):
            dest=OUT/'results'/f'{phase}_{step:05d}_{kind}.json.gz'
            if kind=='ema' and step==0:
                # Identical weights at initialization, reuse exact matched rollout.
                import shutil
                shutil.copyfile(dests['raw'],dest)
            else:
                cm=use_ema(params,ema) if kind=='ema' else contextlib.nullcontext()
                with cm,torch.random.fork_rng(devices=[d.index or 0]):
                    evaluate(m,ae,teacher,emb,mu,sd,semantic,d,dest,STORE/f'{phase}_{step:05d}_{kind}_vis')
            dests[kind]=dest
        m.train();m.clip_model.eval()
        return dests
    def proxy(phase,step,ema,coef):
        m.eval();rows=[]
        with torch.no_grad(),torch.random.fork_rng(devices=[d.index or 0]):
            for start in range(0,len(panel),4):
                b=valadapter.batch([r['entry'] for r in panel[start:start+4]],seed_value=90017)
                torch.manual_seed(92000+start)
                _,ts=select_loss(m,b,ae,mu,sd,teacher,coef)
                rows.append({k:float(ts[k]) for k in ('reconstruction','height','pitch','velocity','penetration','physical')})
        write_json(OUT/'results'/f'{phase}_{step:05d}_proxy.json',rows)
        m.train();m.clip_model.eval()
    valadapter=CanonicalAdapter(va,emb,teacher,ae,mu,sd,d)
    def screen(base,paths,phase,step):
        r={}
        for kind,path in paths.items():
            rows=read(path);r[kind]=dict(all=compare(base,rows),moving=compare(base,rows,moving))
        write_json(OUT/'results'/f'{phase}_{step:05d}_paired.json',r)
        return r
    def train_phase(phase,limit,milestones,coef,base_rows):
        opt=torch.optim.AdamW(params,lr=2e-5,betas=(.9,.99),weight_decay=0.)
        ema=[p.detach().clone() for p in params]
        batches=schedule(tr,2,16);epoch=2;offset=2964;warnings=[]
        m.train();m.clip_model.eval()
        for step in range(1,limit+1):
            if offset>=len(batches):epoch+=1;offset=0;batches=schedule(tr,epoch,16)
            b=adapter.batch(batches[offset],seed_value=13407+step,crop=True);offset+=1
            opt.zero_grad(set_to_none=True)
            loss,terms=select_loss(m,b,ae,mu,sd,teacher,coef)
            log=step==1 or step in milestones
            row=dict(phase=phase,step=step,coefficient=coef)
            if log:
                ng=torch.autograd.grad(terms['reconstruction'],params,retain_graph=True,allow_unused=True)
                pg=torch.autograd.grad(terms['physical'],params,retain_graph=True,allow_unused=True)
                mv=movement(terms['decoded'],mu,sd,b[1],b[4])
                mg={k:torch.autograd.grad(v,params,retain_graph=True,allow_unused=True) for k,v in mv.items()}
                before=[p.detach().clone() for p in params]
                row.update(native_norm=norm(ng),physical_norm=norm(pg),cosine=cosine(ng,pg),
                    negative_native_direction={k:-dot(ng,v) for k,v in mg.items()},
                    negative_physical_direction={k:-dot(pg,v) for k,v in mg.items()},
                    **{k:float(terms[k].detach()) for k in ('reconstruction','height','pitch','velocity','penetration','physical')})
                del ng,pg
            loss.backward();gn=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_mul_(ema,.999);torch._foreach_add_(ema,[p.detach() for p in params],alpha=.001)
                if log:
                    delta=[p.detach()-v for p,v in zip(params,before)]
                    row.update(gradient_norm=float(gn),update_norm=norm(delta),
                               actual_update_linear_movement={k:dot(v,delta) for k,v in mg.items()})
                    del before,delta,mg
            if log:
                with (OUT/'results/train_log.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print('update',phase,step,row['reconstruction'],flush=True)
            del b,loss,terms
            if step not in milestones:continue
            checkpoint(phase,step,ema,opt,coef)
            paths=milestone(phase,step,ema);proxy(phase,step,ema,coef)
            if base_rows is None:base_rows=read(paths['raw'])
            result=screen(base_rows,paths,phase,step)
            flags={k:v['ratio'] for k,v in result['raw']['moving'].items()
                   if k in ('root_speed_m_s','swing_speed_m_s') and v['ratio'] is not None and v['ratio']<.9}
            severe=any(v<.7 for v in flags.values())
            sustained=bool(warnings and set(flags)&set(warnings[-1]))
            warnings.append(flags)
            write_json(OUT/'results'/f'{phase}_{step:05d}_gate.json',dict(flags=flags,severe=severe,sustained=sustained))
            print('gate',phase,step,flags,'stop',severe or sustained,flush=True)
            publish(f'{phase} {step}')
            if severe or sustained:return step,ema,base_rows,False
            if phase=='recon' and step==100:
                initial=json.loads((OUT/'results/recon_00000_proxy.json').read_text())
                current=json.loads((OUT/'results/recon_00100_proxy.json').read_text())
                if np.mean([x['reconstruction'] for x in current])<=1.05*np.mean([x['reconstruction'] for x in initial]):
                    return step,ema,base_rows,True
                if flags:return step,ema,base_rows,False
        if phase=='recon':
            initial=json.loads((OUT/'results/recon_00000_proxy.json').read_text())
            current=json.loads((OUT/'results'/f'recon_{limit:05d}_proxy.json').read_text())
            if warnings[-1] or np.mean([x['reconstruction'] for x in current])>1.05*np.mean([x['reconstruction'] for x in initial]):
                return limit,ema,base_rows,False
        return limit,ema,base_rows,True
    # Phase 1 step zero is the original direct-only checkpoint, never the failed continuation.
    ema=[p.detach().clone() for p in params]
    paths=milestone('recon',0,ema);proxy('recon',0,ema,0.)
    baseline=read(paths['raw'])
    write_json(OUT/'results/recon_00000_gate.json',dict(reference='direct-only initialization'))
    publish('reconstruction baseline')
    step,ema,_,ok=train_phase('recon',250,set(PHASE1[1:]),0.,baseline)
    if not ok:
        write_json(OUT/'outcome.json',dict(status='stopped_reconstruction_movement',step=step))
        publish('reconstruction stop');return
    # Raw endpoint is the predeclared Phase 2 comparator. Reset optimizer and EMA.
    ref=read(OUT/'results'/f'recon_{step:05d}_raw.json.gz')
    cal=calibrate(m,params,adapter,schedule(tr,2,16),ae,mu,sd,teacher,d)
    write_json(OUT/'calibration.json',cal);coef=cal['coefficient']
    publish('phase two calibration')
    # Phase 2 starts from raw Phase 1 weights with a fresh optimizer and EMA.
    # The two initial weight sets are identical to the Phase 1 raw endpoint.
    import shutil
    for kind in ('raw','ema'):
        shutil.copyfile(OUT/'results'/f'recon_{step:05d}_raw.json.gz',
                        OUT/'results'/f'physics_00000_{kind}.json.gz')
    write_json(OUT/'results/physics_00000_gate.json',dict(reference=f'recon_{step:05d}_raw'))
    publish('physics baseline')
    step2,ema,_,ok=train_phase('physics',1000,set(PHASE2),coef,ref)
    write_json(OUT/'outcome.json',dict(status='completed' if ok else 'stopped_movement',
        reconstruction_step=step,physics_step=step2,coefficient=coef))
    publish('final gate')

if __name__=='__main__':main()
