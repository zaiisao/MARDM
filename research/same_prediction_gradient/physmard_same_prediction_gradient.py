#!/usr/bin/env python3
"""Frozen-checkpoint same-prediction reconstruction diagnostic.

Run in the existing MARDM environment from branch
research/physical-likelihood-continuation. No persistent parameter or optimizer updates.
Compares actual old objective with reconstruction on the EXACT decoded
two-call DDIM latent estimate used by the physical NLL. Compares raw gradient
directions and counterfactual next AdamW update with the saved moments.
Effects are first-order predictions on fixed proxy inputs, not generation. Optional reversible finite-step replay verifies the directional predictions.
"""
import argparse, collections, json, math, os, subprocess, sys
from pathlib import Path
import numpy as np

def self_test():
    # Validate magnitude matching and bias-corrected AdamW arithmetic.
    x=np.array([.3,-.9]);g=np.array([.2,1.]);m=np.array([.01,-.2]);v=np.array([.04,.1])
    b1,b2=.9,.99;t=4;lr=.001;eps=1e-8
    s=np.linalg.norm(g)/np.linalg.norm(x)
    assert np.isclose(np.linalg.norm(s*x),np.linalg.norm(g))
    nm=b1*m+(1-b1)*g;nv=b2*v+(1-b2)*g*g
    delta=-lr*(nm/(1-b1**t))/(np.sqrt(nv/(1-b2**t))+eps)
    alt=-lr*math.sqrt(1-b2**t)/(1-b1**t)*nm/(np.sqrt(nv)+eps*math.sqrt(1-b2**t))
    assert np.allclose(delta,alt,rtol=1e-13)
    # A negative sticking directional derivative is useful, but zero motion
    # can still be harmful when the reference is moving.
    root=np.array([.2,0.]);rel=np.array([-.1,0.]);ref=np.array([.4,0.])
    dv=-(root+rel);assert np.dot(root,dv)<0
    assert np.dot(root-ref,dv)>0
    print('PASS: magnitude matching, AdamW bias correction, movement sign fixture')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',default='.');ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--output',default='research/same_prediction_gradient/results')
    ap.add_argument('--train-batches',type=int,default=4);ap.add_argument('--val-batches',type=int,default=4)
    ap.add_argument('--batch',type=int,default=4);ap.add_argument('--timesteps',default='25,49')
    ap.add_argument('--self-test',action='store_true');ap.add_argument('--skip-replay',action='store_true')
    a=ap.parse_args();self_test()
    if a.self_test:return
    import torch
    root=Path(a.repo).resolve();sys.path.insert(0,str(root));os.chdir(root)
    from research.physical_likelihood_continuation import common as c
    from research.full_dataset_contact_diffusion_recovery.train import schedule
    from models.MARDM import MARDM
    from models.foot_contact.geometry import support_point_positions
    from models.foot_contact.semantics import classify_contact_transitions,support_indices,STICK
    from utils.motion_process import recover_from_ric
    d=a.device;torch.set_num_threads(2);c.seed(3407)
    # Use consistent attention kernels for gradient and no-grad replays.
    if hasattr(torch.backends, 'mha'):torch.backends.mha.set_fastpath_enabled(False)
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    log=out/'cases.jsonl'
    if log.exists():raise RuntimeError('Use a new output directory.')
    def emit(row):
        with log.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    def norm(gs):
        return math.sqrt(sum(float(g.detach().float().square().sum()) for g in gs if g is not None))
    def dot(gs,hs):
        return sum(float((g.detach().float()*h.detach().float()).sum()) for g,h in zip(gs,hs) if g is not None and h is not None)
    def cos(gs,hs):return dot(gs,hs)/max(norm(gs)*norm(hs),1e-30)
    def add(gs,hs,alpha=1.,beta=1.):
        return [None if g is None and h is None else
                (beta*h if g is None else alpha*g if h is None else alpha*g+beta*h)
                for g,h in zip(gs,hs)]
    def grad(loss,retain=False):
        return list(torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True))
    def scalar(x):return float(x.detach().cpu())
    def vecnorm(x):return (x.square().sum(-1)+1e-12).sqrt()
    def mean_valid(x,m):
        return x[m].mean() if bool(m.any()) else None
    c.verify()
    man=json.loads((c.OUT/'CHECKPOINT_MANIFEST.json').read_text());spec=man['source_resume']
    if c.sha(Path(spec['path']))!=spec['sha256']:raise RuntimeError('Source resume checkpoint hash changed')
    coef=float(json.loads((c.OUT/'CALIBRATION.json').read_text())['coefficient'])
    tr,va,emb,teacher,dep,ae,mu,sd=c.load_frozen(d);del dep
    m=c.generator(d).eval();m.encode_text=lambda txt:txt
    named=[(n,p) for n,p in m.named_parameters() if p.requires_grad];params=[p for n,p in named]
    opt=torch.optim.AdamW(params,lr=2e-5,betas=(.9,.99),weight_decay=0.)
    ck=torch.load(spec['path'],map_location='cpu',weights_only=False)
    assert ck['step']==10000
    inc=m.load_state_dict(ck['raw'],strict=False)
    if inc.unexpected_keys or any(not k.startswith('clip_model.') for k in inc.missing_keys):
        raise RuntimeError(str(inc))
    opt.load_state_dict(ck['optimizer']);epoch=ck['epoch'];offset=ck['offset'];del ck
    assert len(opt.param_groups)==1
    pg=opt.param_groups[0];assert not pg.get('amsgrad',False) and not pg.get('maximize',False)
    lr=pg['lr'];beta1,beta2=pg['betas'];eps=pg['eps'];wd=pg['weight_decay']
    scales={k:float(v) for k,v in teacher.scales().items()}
    # Production has clip 1. Use the exact clipped gradient and saved moments,
    # but never call optimizer.step or mutate weights/moments.
    def adam_delta(gs):
        clip=min(1.,1./(norm(gs)+1e-6))
        out=[]
        with torch.no_grad():
            for p,g in zip(params,gs):
                if g is None:out.append(None);continue
                ss=opt.state[p]
                st=int(ss['step'].item())+1 if ss else 1
                g=g*clip
                lm=ss['exp_avg']*beta1+(1-beta1)*g if ss else (1-beta1)*g
                lv=ss['exp_avg_sq']*beta2+(1-beta2)*g.square() if ss else (1-beta2)*g.square()
                delta=-(lr/(1-beta1**st))*lm/(lv.sqrt()/math.sqrt(1-beta2**st)+eps)-lr*wd*p
                out.append(delta)
        return out
    # Physical movement metrics from the same world estimate. Root and swing
    # match the continuation monitor (3D; toe joints for air-air). Sticking is
    # horizontal destination support speed under fixed supplied plan.
    def movement(world,st,g,lens):
        B,F=world.shape[:2];valid=torch.arange(F-1,device=d)[None,:]<(lens-1)[:,None]
        r=vecnorm(torch.diff(world[:,:,0],dim=1)*20)
        toe=world[:,:,[10,11]].transpose(1,2)
        swing=vecnorm(torch.diff(toe,dim=2)*20)
        air=(st[:,:,1:]==0)&(st[:,:,:-1]==0)&valid[:,None,:]
        ankle=world[:,:,[7,8]].transpose(1,2)
        framevalid=torch.arange(F,device=d)[None,None,:]<lens[:,None,None]
        ankle=torch.where(framevalid[...,None],ankle,torch.zeros_like(ankle))
        toe=torch.where(framevalid[...,None],toe,ankle+torch.tensor([1.,0.,0.],device=d))
        pts=support_point_positions(ankle.reshape(-1,F,3),toe.reshape(-1,F,3),g.reshape(-1,6)).reshape(B,2,F,3,3)
        idx=support_indices(st[:,:,1:])[...,None,None].expand(-1,-1,-1,1,3)
        v=(pts[:,:,1:].gather(3,idx)-pts[:,:,:-1].gather(3,idx)).squeeze(3)[...,[0,2]]*20
        sm=(classify_contact_transitions(st[:,:,:-1],st[:,:,1:])==STICK)&valid[:,None,:]
        return dict(root_speed=mean_valid(r,valid),swing_speed=mean_valid(swing,air),
                    stick_speed=mean_valid(vecnorm(v),sm))
    tr_ad=c.Adapter(tr,emb,teacher,ae,mu,sd,d);va_ad=c.Adapter(va,emb,teacher,ae,mu,sd,d)
    train_sched=schedule(tr,epoch,16)
    ids=np.linspace(0,len(train_sched)-1,a.train_batches,dtype=int) if a.train_batches else []
    config=json.loads((root/'research/full_dataset_contact_diffusion_recovery/TRAINING_CONFIG.json').read_text())
    panel=config['validation_panel'];panel=[tuple(z) for z in panel]
    groups=[('train',int(i),train_sched[i][:a.batch]) for i in ids]
    groups += [('validation',i,panel[i*a.batch:(i+1)*a.batch]) for i in range(a.val_batches) if i*a.batch<len(panel)]
    if not groups:raise RuntimeError('no groups')
    (out/'run.json').write_text(json.dumps(dict(args=vars(a),source=spec,coef=coef,
        loss='native MSE vs native MSE on exact all-valid two-call predicted x0, norm-matched for direction isolation; original B fixed',
        optimizer={k:str(pg[k]) for k in ('lr','betas','eps','weight_decay')},epoch=epoch,offset=offset,
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        comparison='frozen weights; no optimizer updates; local VJP effects, not full rollout',
        panel=groups),indent=2))
    replayed=set()
    for group_i,(split,idx,items) in enumerate(groups):
        ad=tr_ad if split=='train' else va_ad;ds=tr if split=='train' else va
        b=ad.batch(items,seed_value=3407+group_i,crop=split=='train')
        z,l,txt,g,st,raw,lens=b
        source=[ds['motions'][x[0]]['src'] for x in items]
        c.seed(85000+group_i)
        ln=MARDM.forward_loss(m,z,txt,l,geometry=g,contact_states=st,diffusion_objective='native')
        gn=grad(ln);native_norm=norm(gn);native_value=scalar(ln);del ln
        with torch.no_grad():
            # Match production padding of the physics estimator, including frozen
            # decoder's exact boundary behavior. Raw reference is also retained.
            ae_target=ae.decode(z)
            ref_world=recover_from_ric(raw,22)
            ae_world=recover_from_ric(ae_target*sd+mu,22)
            ref_meas=movement(ref_world,st,g,lens);ae_meas=movement(ae_world,st,g,lens)
            ref_meas={k:scalar(v) if v is not None else None for k,v in ref_meas.items()}
            ae_meas={k:scalar(v) if v is not None else None for k,v in ae_meas.items()}
        pad=torch.arange(z.shape[-1],device=d)[None,:]<l[:,None]
        c.seed(86000+group_i);noise=torch.randn_like(z)
        for t in [int(s) for s in a.timesteps.split(',')]:
            c.seed(87000+group_i)
            capture={}
            def decoder(lat):
                capture['latent']=lat
                return ae.decode(lat)
            ts=torch.full((len(l),),t,device=d,dtype=torch.long)
            pred,B,met,_=m.differentiable_physics_proxy(z,txt,l,decoder=decoder,mean=mu,std=sd,
                geometry=g,contact_states=st,contact_calibration=scales,sequence_t=ts,noise=noise)
            # This tensor is the exact one that was decoded by the physics loss.
            exact=capture['latent']
            assert exact.shape==z.shape
            Lsame=(exact.transpose(1,2)[pad]-z.transpose(1,2)[pad]).square().mean()
            gs=grad(Lsame,retain=True);gb=grad(B,retain=True)
            sn,bn=norm(gs),norm(gb)
            if min(native_norm,sn,bn)<=0:raise RuntimeError('zero component gradient')
            q=native_norm/sn # direction/magnitude control, not proposed adaptive training weight
            # Test whether matched reconstruction protects useful movement.
            # Native-only is a virtual reference, not a separate training arm.
            # Both physics combinations have identical component norm budgets.
            candidates={'native_only':gn,'current':add(gn,gb,beta=coef),
                        'matched':add(gs,gb,alpha=q,beta=coef)}
            updates={k:adam_delta(v) for k,v in candidates.items()}
            world=recover_from_ric(pred*sd+mu,22)
            metrics=movement(world,st,g,lens)
            valid=torch.arange(pred.shape[1],device=d)[None,:]<lens[:,None]
            # Error on the very same complete decoded estimate, target from
            # recorded motion (not a generated counterfactual).
            metrics['world_mse_to_recorded']=(world[valid]-ref_world[valid]).square().mean()
            metrics['world_mse_to_ae']=(world[valid]-ae_world[valid]).square().mean()
            metrics['same_latent_mse']=Lsame;metrics['physical_nll']=B
            # Keep report on physical loss, movement, and exact reconstruction.
            metric_names=[k for k,v in metrics.items() if v is not None]
            result={}
            for j,k in enumerate(metric_names):
                y=metrics[k]
                gy=grad(y,retain=j<len(metric_names)-1)
                sdct={name:-dot(gy,g)/max(norm(g),1e-30) for name,g in candidates.items()}
                per_adam={name:dot(gy,delta) for name,delta in updates.items()}
                # Direct gradient direction (equal L2 parameter step) and
                # first-order next actual AdamW step including saved momentum.
                result[k]=dict(base=scalar(y),ref=ref_meas.get(k),ae_ref=ae_meas.get(k),
                    gd_per_unit_norm=sdct,adam_first_order_delta=per_adam,
                    individual_gd=dict(native=-dot(gy,gn)/native_norm,
                        same=-dot(gy,gs)/sn,physical=-dot(gy,gb)/bn))
                del gy
            row=dict(split=split,index=idx,sources=source,entries=items,lengths=lens.tolist(),t=t,
                native_mse=native_value,same_mse=scalar(Lsame),physics_nll=scalar(B),lambda_phys=coef,
                native_norm=native_norm,same_norm=sn,physics_norm=bn,same_norm_scale=q,
                raw_gradient_cosines=dict(native_same=cos(gn,gs),native_physical=cos(gn,gb),same_physical=cos(gs,gb)),
                weighted_physics_over_native=coef*bn/native_norm,
                combined_norms={k:norm(v) for k,v in candidates.items()},
                adam_delta_norms={k:norm(v) for k,v in updates.items()},
                metrics=result)
            if not a.skip_replay and split not in replayed and t==max(int(s) for s in a.timesteps.split(',')):
                # Verify first-order effects with the exact hypothetical next step,
                # on one train and one validation batch. Temporarily perturb only
                # in-memory parameter tensors; restore bitwise before continuing.
                # No optimizer.step(), state mutation, or checkpoint saves.
                with torch.no_grad():
                    saved=[p.detach().clone() for p in params]
                    def eval_same():
                        c.seed(87000+group_i);cap={}
                        def dec(v):cap['z']=v;return ae.decode(v)
                        y,bn,_,_=m.differentiable_physics_proxy(z,txt,l,decoder=dec,mean=mu,std=sd,
                                geometry=g,contact_states=st,contact_calibration=scales,sequence_t=ts,noise=noise)
                        w=recover_from_ric(y*sd+mu,22);mes=movement(w,st,g,lens)
                        mes['world_mse_to_recorded']=(w[valid]-ref_world[valid]).square().mean()
                        mes['world_mse_to_ae']=(w[valid]-ae_world[valid]).square().mean()
                        mes['same_latent_mse']=(cap['z'].transpose(1,2)[pad]-z.transpose(1,2)[pad]).square().mean()
                        mes['physical_nll']=bn
                        return {k:scalar(v) for k,v in mes.items() if v is not None}
                    try:
                        baseline=eval_same()
                        row['finite_replay_baseline_error']={k:baseline[k]-result[k]['base'] for k in baseline}
                        row['finite_replay_parity']=all(math.isclose(baseline[k],result[k]['base'],rel_tol=2e-4,abs_tol=2e-5) for k in baseline)
                        if row['finite_replay_parity']:
                            replay={}
                            for name in ('current','matched'):
                                for p0,b0,delta in zip(params,saved,updates[name]):
                                    p0.copy_(b0 if delta is None else b0+delta)
                                vals=eval_same()
                                replay[name]={k:vals[k]-baseline[k] for k in baseline}
                            row['finite_replay_delta']=replay
                    finally:
                        for p0,b0 in zip(params,saved):p0.copy_(b0)
                        assert all(torch.equal(p0,b0) for p0,b0 in zip(params,saved))
                    del saved
                replayed.add(split)
            emit(row);print(split,idx,t,json.dumps({k:v['adam_first_order_delta'] for k,v in result.items()}),flush=True)
            del gs,gb,candidates,updates,world,metrics,result,B,met,Lsame,exact,pred,capture
        del gn,b
    rows=[json.loads(s) for s in log.read_text().splitlines()]
    summaries=[]
    def median(x):return float(np.median(x)) if x else None
    for split in sorted(set(r['split'] for r in rows)):
        for t in sorted(set(r['t'] for r in rows)):
            rr=[r for r in rows if r['split']==split and r['t']==t]
            if not rr:continue
            for k in ('root_speed','swing_speed','stick_speed','world_mse_to_recorded','world_mse_to_ae','same_latent_mse','physical_nll'):
                rs=[r['metrics'][k] for r in rr if k in r['metrics']]
                if not rs:continue
                ds=[r['adam_first_order_delta'] for r in rs]
                # Positive movement change is beneficial only where movement
                # was below the same reference. Report that subset separately.
                under=[r for r in rs if r['ref'] is not None and r['base']<r['ref']]
                summaries.append(dict(split=split,t=t,metric=k,n=len(rs),
                    baseline_median=median([r['base'] for r in rs]),
                    reference_median=median([r['ref'] for r in rs if r['ref'] is not None]),
                    adam_delta_median={h:median([r[h] for r in ds]) for h in ('native_only','current','matched')},
                    paired_matched_minus_current_median=median([r['matched']-r['current'] for r in ds]),
                    equal_L2_gd_median={h:median([r['gd_per_unit_norm'][h] for r in rs]) for h in ('native_only','current','matched')},
                    n_under_reference=len(under),
                    under_ref_matched_improves_vs_current=sum(r['adam_first_order_delta']['matched']>r['adam_first_order_delta']['current'] for r in under)))
    (out/'summary.json').write_text(json.dumps(summaries,indent=2,allow_nan=False))
    print('Finished frozen comparisons; no persistent weights or optimizer state updated.')

if __name__=='__main__':main()
