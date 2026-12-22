"""Single bounded oracle-root continuation, matched to derived_nll_verification."""
import argparse,contextlib,json,math,re
from pathlib import Path
import torch
import torch.nn.functional as F
from physmard_direct_profile import verify_dependencies,sha256
from research.upstream_aligned_continuation.run import (
    Setup,schedule,load_semantic,compare,read,write,atomic,PANEL,CACHE,DATA)
from research.oracle_root_velocity.probe import capture,components
from research.oracle_root_velocity_training.evaluation import evaluate
from research.correlated_sticking.metrics import compare_extra
from utils.motion_process import recover_from_ric

def prepare(s,items,seed):
    _,l,txt,g,st,raw,lens=s.adapter.batch(items,seed_value=seed,crop=True)
    valid=torch.arange(raw.shape[1],device=s.d)[None]<lens[:,None]
    x=torch.where(valid[...,None],(raw-s.mu)/s.sd,0.)
    with torch.no_grad():
        z=s.ae.encode(F.pad(x,(0,0,0,196-x.shape[1])))
        st=F.pad(st,(0,196-st.shape[-1]))
        frames=int(l.max())*4
        world=recover_from_ric(F.pad(raw,(0,0,0,196-raw.shape[1]))[:,:frames],22)
        gt=components(world,g,st,lens)
    return (z,l,txt,g,st,lens),gt

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda:2')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reuse-baseline',action='store_true')
    a=p.parse_args();d=torch.device(a.device)
    if d.type!='cuda' or d.index is None or not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=a.reuse_baseline)
    if a.reuse_baseline and (not (out/'00000_raw.json.gz').exists() or (out/'train_log.jsonl').exists()):
        raise RuntimeError('Baseline reuse requires an untrained output directory')
    verify_dependencies([DATA/'Mean.npy',DATA/'Std.npy',CACHE/'caption_embs.pt',
        Path('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar')])
    s=Setup(d,0.);s.mode()
    assert all(not p.requires_grad for m in (s.ae,s.teacher,s.prior,s.m.clip_model) for p in m.parameters())
    opt=torch.optim.AdamW(s.params,lr=2e-5,betas=(.9,.99),weight_decay=0.)
    ema=[p.detach().clone() for p in s.params]
    semantic=load_semantic(d)
    val=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    moving={r['source'] for r in json.loads(PANEL.read_text())['rows']
        if re.search(r'walk|run|jog|jump|hop|slide|shuffle|dance|stroll|turn',r['caption'],re.I)}
    batches=schedule(s.tr,2,16)
    write(out/'config.json',dict(base='f0d364bf9afc26f7aa1c0fa256e4fa98e54e5df7',
        initialization='load_upstream_aligned_profile; identical to derived_nll_verification',
        objective='derived_nll minus independent sticking quadratic plus oracle sticking quadratic',
        seed=3407,batch=16,epoch=2,offset=2964,lr=2e-5,betas=[.9,.99],weight_decay=0.,
        clip=1.,ema=.999,updates=25,device=str(d),trainable=s.names,
        generation=dict(panel=str(PANEL),cfg=1.,mar=18,ddpm=50),moving_sources=sorted(moving)))
    @contextlib.contextmanager
    def averaged():
        saved=[p.detach().clone() for p in s.params]
        try:
            with torch.no_grad():
                for p,v in zip(s.params,ema):p.copy_(v)
            yield
        finally:
            with torch.no_grad():
                for p,v in zip(s.params,saved):p.copy_(v)
    def panel(step,kind):
        path=out/f'{step:05d}_{kind}.json.gz'
        with averaged() if kind=='ema' else contextlib.nullcontext():
            evaluate(s,semantic,path,out/f'{step:05d}_{kind}_vis',val)
        s.mode()
        return read(path)
    baseline=read(out/'00000_raw.json.gz') if a.reuse_baseline else panel(0,'raw')
    # Identical initial raw and EMA weights; retain both labels without resampling.
    import shutil
    shutil.copyfile(out/'00000_raw.json.gz',out/'00000_ema.json.gz')
    historical=read(Path('research/upstream_aligned_continuation/results/00000_raw.json.gz'))
    native_rows=[r for r in baseline if r.get('root_mode','native')=='native']
    native=[{k:r.get(k) for k in h} for h,r in zip(historical,native_rows)]
    assert len(native_rows)==len(historical)
    if historical!=native:raise RuntimeError('Initial native generation differs from archived baseline')
    write(out/'baseline_parity.json',dict(exact_native_rows=True,rows=len(historical)))
    comparisons={};gate=False;step=0
    for step in range(1,26):
        b,gt=prepare(s,batches[2964+step-1],13407+step)
        opt.zero_grad(set_to_none=True)
        total,t,orig,oracle,metrics,parts,_=capture(s,b,gt)
        loss=total-t['velocity']+oracle
        row=dict(step=step,total=float(loss.detach()),
            **{k:float(t[k].detach()) for k in ('reconstruction','native_mse','height','pitch','penetration')},
            original_stick=float(orig.detach()),oracle_stick=float(oracle.detach()),
            **{k:float(v.detach()) for k,v in metrics.items()})
        if step==1:
            archived=json.loads(Path('research/oracle_root_velocity/results.json').read_text())['rows'][0]
            for k,v in archived['losses'].items():
                actual=float(t[k].detach()) if k in ('reconstruction','physical') else float(
                    orig.detach() if k=='original_stick' else oracle.detach())
                if not math.isclose(actual,v,rel_tol=2e-5,abs_tol=2e-5):
                    raise RuntimeError(('first batch parity',k,actual,v))
            write(out/'first_batch_parity.json',dict(passed=True,observed=row,
                reference='research/oracle_root_velocity/results.json initial/0'))
        if not all(math.isfinite(v) for v in row.values()):raise RuntimeError('Nonfinite loss')
        loss.backward()
        row['gradient_norm']=float(torch.nn.utils.clip_grad_norm_(s.params,1.,error_if_nonfinite=True))
        opt.step()
        with torch.no_grad():
            torch._foreach_mul_(ema,.999)
            torch._foreach_add_(ema,[p.detach() for p in s.params],alpha=.001)
        with (out/'train_log.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        del loss,total,t,orig,oracle,metrics,parts,_
        print('update',step,flush=True)
        if step in (1,5,10,25):
            for kind in ('raw','ema'):
                current=panel(step,kind)
                comparisons[f'{step:05d}_{kind}']=dict(all=compare(baseline,current),
                    moving=compare(baseline,current,moving),extra=compare_extra(baseline,current))
            write(out/'progress.json',dict(step=step,comparisons=comparisons))
            mov=comparisons[f'{step:05d}_raw']['moving']
            gate=any(mov[k]['ratio'] is not None and mov[k]['ratio']<.7
                     for k in ('root_speed_m_s','swing_speed_m_s'))
            if gate:
                print('Movement suppression gate triggered',flush=True);break
    checkpoint=out/f'step_{step:05d}.pt'
    atomic(dict(names=s.names,raw=[p.detach().cpu() for p in s.params],
        ema=[v.cpu() for v in ema],step=step,objective='oracle_root_sticking_derived_nll'),checkpoint)
    write(out/'checkpoint_manifest.json',dict(path=str(checkpoint),sha256=sha256(checkpoint),
        step=step,config=str(out/'config.json'),base='f0d364bf9afc26f7aa1c0fa256e4fa98e54e5df7'))
    write(out/'outcome.json',dict(step=step,stopped_for_suppression=gate,comparisons=comparisons))
    print('complete',step,flush=True)

if __name__=='__main__':main()
