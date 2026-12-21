#!/usr/bin/env python3
"""Frozen contact input -> physical x0 Jacobian audit, recovery branch 1b5b8ac.

Run from repository root in the existing experiment environment:
 python /path/to/physmard_condition_input_jacobian.py --repo . --device cuda:0
No training or production edits. Output JSONL, NPZ maps, and summary.
The derivative is along a straight line between actual learned state embeddings,
not a derivative of a discrete integer label. Native replay is one x0 prediction
at fixed sampled reverse-chain inputs, not differentiation through a whole rollout.
"""
import argparse, collections, gc, json, os, subprocess, sys, time
from pathlib import Path
from unittest.mock import patch
import numpy as np

def interventions(s, parity=0):
    """One deterministic example per edit type, balanced side preference by source.
    s: [2,T]; return name, alternative plan, signed target map, point, metric.
    Every edit changes only its specified frames, never geometry.
    """
    s=np.asarray(s, dtype=np.int64)
    assert s.ndim==2 and s.shape[0]==2 and np.all((0<=s)&(s<=6))
    T=s.shape[1]; out=[]
    sides=(parity%2,1-parity%2)
    def append(name,a,w,point,metric):
        assert np.any(a!=s) and np.any(w)
        out.append(dict(name=name,alt=a,weight=w,point=point,metric=metric))
    def run_edit(name, mapping, metric):
        for f in sides:
            for i in range(1,T-3):
                old=int(s[f,i])
                if old not in mapping or not np.all(s[f,i:i+4]==old): continue
                new=mapping[old]; a=s.copy(); a[f,i:i+4]=new
                w=np.zeros_like(s,dtype=float)
                if metric=='speed':
                    w[f,i+1:i+4]=-1 # interior edges only
                elif metric=='height':
                    w[f,i:i+4]=1 if new==0 else -1
                else: w[f,i:i+4]=1 # multiplied by calibrated pitch direction later
                append(name,a,w,2 if metric=='speed' and old>=5 else 1,metric)
                return
    run_edit('air_to_flat',{0:1},'height')
    run_edit('flat_to_air',{1:0,2:0},'height')
    run_edit('slide_to_stick',{2:1,4:3,6:5},'speed')
    run_edit('flat_to_tip',{1:5,2:6},'pitch')
    # Within-token phase change with exactly identical multiset of state IDs.
    found=False
    for f in sides:
        for i in range(0,T-3,4):
            b=s[f,i:i+4]; air=np.flatnonzero(b==0); contact=np.flatnonzero((b==1)|(b==2))
            if not len(air) or not len(contact): continue
            p,q=i+int(air[0]),i+int(contact[0]); a=s.copy()
            a[f,p],a[f,q]=s[f,q],s[f,p]
            w=np.zeros_like(s,float);w[f,p]=-1;w[f,q]=1
            append('within_token_phase',a,w,1,'height');found=True;break
        if found:break
    for i in range(1,T-3):
        a0=s[:,i:i+4]
        if not np.all(a0==a0[:,:1]):continue
        if sorted(a0[:,0].tolist()) not in ([0,1],[0,2]):continue
        a=s.copy();a[:,i:i+4]=a0[::-1]
        w=np.zeros_like(s,float);w[:,i:i+4]=np.where(a[:,i:i+4]==0,1,-1)
        append('side_swap',a,w,1,'height');break
    return out

def self_test():
    s=np.array([[0,0,0,0,0,1,1,1,1,1,2,2,2,2,2,0],
                [1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0]])
    es=interventions(s);names={e['name'] for e in es}
    assert {'air_to_flat','flat_to_air','slide_to_stick','flat_to_tip','within_token_phase','side_swap'}<=names,names
    for e in es:
        a,w=e['alt'],e['weight']
        assert np.all((w!=0)<= (a!=s))
        if e['metric']=='height':
            assert np.all(w[w!=0]==np.where(a[w!=0]==0,1,-1))
        if e['name']=='within_token_phase':
            assert np.array_equal(np.sort(a.reshape(2,-1,4),-1),np.sort(s.reshape(2,-1,4),-1))
        if e['metric']=='speed':
            f,j=np.where(w!=0);assert np.all(a[f,j-1]==a[f,j]);assert np.all(a[f,j]%2==1)
    print('PASS: six edit types, signed masks, phase occupancy, sticking edge semantics')
    # Analytic directional check: signed mean + central FD.
    for e in es:
        w=e['weight']; v=np.arange(w.size,dtype=float).reshape(w.shape)/100
        d=w*.03; f=lambda a:((v+a*d)*w).sum()/np.abs(w).sum()
        assert abs((f(.01)-f(-.01))/.02-.03)<1e-12
    print('PASS: central difference and signed response fixtures')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',default='.');p.add_argument('--device',default='cuda:0')
    p.add_argument('--output',default='research/condition_input_jacobian/results')
    p.add_argument('--count',type=int,default=8);p.add_argument('--native-count',type=int,default=4)
    p.add_argument('--models',default='ema_0,ema_10000,J3_reference')
    p.add_argument('--epsilon',type=float,default=.02)
    p.add_argument('--checkpoint',help='Additional EMA checkpoint, selected as continued')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    self_test()
    if a.self_test:return
    import torch
    root=Path(a.repo).resolve();sys.path.insert(0,str(root));os.chdir(root)
    from research.full_dataset_contact_diffusion_recovery import common as c
    from research.full_dataset_contact_diffusion_recovery.evaluate import panel
    from models.foot_contact.geometry import support_point_positions,foot_frame,flat_ankle_to_toe_angle
    from utils.motion_process import recover_from_ric
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    maps=out/'maps';maps.mkdir(exist_ok=True)
    if (out/'cases.jsonl').exists():raise RuntimeError('Choose a new output directory; refusing to mix runs')
    log=out/'cases.jsonl'
    def emit(r):
        with log.open('a') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
    def num(x):return float(x.detach().cpu()) if torch.is_tensor(x) else float(x)
    def cpu(x):return x.detach().float().cpu().numpy()
    def rms(x):return num(x.square().mean().sqrt())
    def dot(x,y):return num((x.double()*y.double()).sum())
    def check(x,y,tag,atol=3e-5,rtol=3e-5):
        if not torch.allclose(x,y,atol=atol,rtol=rtol):
            raise RuntimeError(f'{tag} mismatch: max abs {num((x-y).abs().max())}')
        return num((x-y).abs().max())
    d=a.device;c.seed(3407);torch.set_num_threads(2)
    if hasattr(torch.backends,'mha'):torch.backends.mha.set_fastpath_enabled(False)
    if hasattr(torch.backends,'cuda'):
        torch.backends.cuda.matmul.allow_tf32=False
        if hasattr(torch.backends.cuda,'enable_flash_sdp'):torch.backends.cuda.enable_flash_sdp(False)
        if hasattr(torch.backends.cuda,'enable_mem_efficient_sdp'):torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda,'enable_math_sdp'):torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cudnn.allow_tf32=False
    c.verify()
    manifest=json.loads((c.OUT/'CHECKPOINT_MANIFEST.json').read_text())
    if a.checkpoint:
        path=Path(a.checkpoint).resolve()
        manifest['continued']=dict(path=str(path),sha256=c.sha(path))
    models=['continued'] if a.checkpoint else a.models.split(',')
    for k in models:
        spec=manifest[k];assert c.sha(Path(spec['path']))==spec['sha256'],k
    tr,va,emb,teacher,dep,ae,mu,sd=c.load_frozen(d);del tr,dep
    ad=c.Adapter(va,emb,teacher,ae,mu,sd,d)
    pfile=c.OUT/'eval_panel_18.json'
    if pfile.exists():pan=json.loads(pfile.read_text())
    else:
        pan=[dict(index=i,source=va['motions'][it[0]]['src'],entry=list(it),caption=cap) for i,(it,cap) in enumerate(panel(va,18))]
    # Cover all categories before filling from the remainder. Recover original
    # batch-of-four posterior seeds and crop by valid length as native evaluator.
    ids=([0,3,6,9,12,15,1,4,7,10,13,16,2,5,8,11,14,17])[:min(a.count,len(pan))]
    chosen=[]
    for start in range(0,len(pan),4):
        batch=pan[start:start+4]; ix=[j for j in range(len(batch)) if start+j in ids]
        if not ix:continue
        z,l,txt,g,st,raw,lens=ad.batch([x['entry'] for x in batch],seed_value=90017)
        for j in ix:
            L=int(l[j]); rec=batch[j]
            # z was encoded at original batch extent, as in the historical eval.
            chosen.append(dict(rec=rec,z=z[j:j+1,:,:L].clone(),l=l[j:j+1].clone(),
                         txt=txt[j:j+1].clone(),g=g[j:j+1].clone(),st=st[j:j+1,:,:4*L].clone(),
                         raw=raw[j:j+1,:4*L].clone()))
    chosen.sort(key=lambda x:ids.index(x['rec']['index']))
    sc={k:num(v) for k,v in teacher.scales().items()}
    del teacher,ad,va,emb
    (out/'run.json').write_text(json.dumps(dict(args=vars(a),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        manifest={k:manifest[k] for k in models},panel=[x['rec'] for x in chosen],
        note='Frozen Arm C plans, original group seeds; native single-source replay. No claim of full-rollout Jacobian. Units m, m/s, rad.'),indent=2))
    # Functional differentiable equivalent of recovery; parity checked at each baseline.
    def world_of(data):
        ang=torch.cat((torch.zeros_like(data[:,:1,0]),data[:,:-1,0]),1).cumsum(1)
        co,si=torch.cos(2*ang),torch.sin(2*ang)
        def rot(q):
            cc,ss=co,si
            while cc.ndim<q.ndim-1:cc=cc.unsqueeze(-1);ss=ss.unsqueeze(-1)
            x,y,z=q.unbind(-1)
            return torch.stack((cc*x-ss*z,y,ss*x+cc*z),-1)
        dxz=torch.cat((torch.zeros_like(data[:,:1,1:3]),data[:,:-1,1:3]),1)
        inc=rot(torch.stack((dxz[...,0],torch.zeros_like(dxz[...,0]),dxz[...,1]),-1)).cumsum(1)
        r=torch.stack((inc[...,0],data[...,3],inc[...,2]),-1)
        local=rot(data[...,4:67].reshape(data.shape[0],data.shape[1],21,3))
        offset=torch.stack((r[...,0],torch.zeros_like(r[...,0]),r[...,2]),-1)
        return torch.cat((r.unsqueeze(2),local+offset.unsqueeze(2)),2)
    def phys(w,g,point):
        w=w[0];ank=w[:,[7,8]].transpose(0,1);toe=w[:,[10,11]].transpose(0,1)
        pts=support_point_positions(ank,toe,g.reshape(2,6))[:,:,point]
        speed=((pts[:,1:,[0,2]]-pts[:,:-1,[0,2]]).square().sum(-1)*400+1e-10).sqrt()
        speed=torch.cat((torch.zeros_like(speed[:,:1]),speed),1)
        pitch=foot_frame(ank,toe)[-1][...,0]
        return dict(height=pts[...,1],speed=speed,pitch=pitch)
    def native_contexts(m,x):
        """Capture genuine native states and network input t (mapped timestep),
        at MAR calls 0 and 9, first and middle diffusion evaluations."""
        contexts=[]; counter={'mar':-1,'inner':0}; holder={}
        orig_fw=m.forward_with_CFG;orig_net=m.DiffMLPs.net.forward
        gen=m.DiffMLPs.gen_diffusion
        targets={0,gen.num_timesteps//2}
        def fw(latents,cond_vector,padding_mask,*args,**kwargs):
            counter['mar']+=1;counter['inner']=0
            holder.update(inp=latents.detach().clone(),mask=kwargs['mask'].detach().clone(),pad=padding_mask.detach().clone())
            return orig_fw(latents,cond_vector,padding_mask,*args,**kwargs)
        def net(x,t,c):
            pred=orig_net(x,t,c)
            mar,inner=counter['mar'],counter['inner'];counter['inner']+=1
            if mar in (0,9) and inner in targets:
                ctx=dict(holder);ctx.update(name=f'native_mar{mar}_reverse{inner}',xt=x.detach().clone(),
                    t=t.detach().clone(),native_h=c.detach().clone(),native_pred=pred.detach().clone())
                contexts.append(ctx)
            return pred
        c.seed(81000+int(x['rec']['index']))
        with torch.no_grad(),patch.object(m,'forward_with_CFG',new=fw),patch.object(m.DiffMLPs.net,'forward',new=net):
            prior=torch.rand(1,int(x['l'][0]),device=d)
            m.generate(x['txt'],x['l'],18,1,geometry=x['g'],contact_states=x['st'],initial_priorities=prior)
        if len(contexts)!=4:raise RuntimeError(f'Expected four native captures, got {len(contexts)}')
        return contexts
    def teacher_contexts(m,x):
        z=x['z'].transpose(1,2);N=z.shape[1]
        pad=torch.zeros((1,N),device=d,dtype=torch.bool);mask=~pad
        inp=m.mask_latent.repeat(1,N,1).detach()
        q=m.DiffMLPs.train_diffusion
        # q_sample indices are the training schedule's own indices. The actual
        # network timestep follows the diffusion wrapper mapping.
        mapping=getattr(q,'timestep_map',list(range(q.num_timesteps)))
        c.seed(71000+int(x['rec']['index']));noise=torch.randn_like(z[mask])
        for tt in sorted({q.num_timesteps//2,q.num_timesteps-1}):
            t=torch.full((int(mask.sum()),),tt,device=d,dtype=torch.long)
            xt=q.q_sample(z[mask],t,noise=noise)
            yield dict(name=f'teacher_q{tt}_all_masked',inp=inp,pad=pad,mask=mask,
                       xt=xt,t=torch.full_like(t,int(mapping[tt])))
    def run_case(m,x,ctx,e,model):
        st=x['st'];alt=torch.as_tensor(e['alt'][None],device=d,dtype=torch.long)
        w=torch.as_tensor(e['weight'],device=d,dtype=torch.float32)
        metric=e['metric'];point=e['point']
        if metric=='pitch':
            direction=torch.sign(sc['other_pitch_mean']-flat_ankle_to_toe_angle(x['g'].reshape(2,6)))
            w=w*direction[:,None]
        count=num(w.abs().sum())
        if count==0:raise RuntimeError('zero signed target')
        # Purely diagnostic fixed measurement, identical geometry and point at every alpha.
        score=lambda p:(p[metric]*w).sum()/count
        E=m.contact_adapter.state_embedding
        with torch.no_grad():base=E(st);end=E(alt);delta=end-base
        mask=ctx['mask'];flatids=mask.flatten().nonzero().flatten()
        def forward(alpha=None,grad=False,actual=False,parity=False):
            txt=x['txt'].detach().requires_grad_(grad);xt=ctx['xt'].detach().requires_grad_(grad)
            emb=(base+alpha*delta).detach().requires_grad_(grad) if not actual else None
            states=alt if actual else st
            with torch.set_grad_enabled(grad):
                if actual:contact=m.contact_tokens(x['g'],states,ctx['pad'])
                else:
                    hook=E.register_forward_hook(lambda _m,_i,_o:emb)
                    try:contact=m.contact_tokens(x['g'],st,ctx['pad'])
                    finally:hook.remove()
                K=contact[1]
                H=m.forward(ctx['inp'],txt,ctx['pad'],contact=contact)
                pred=m.DiffMLPs.net(xt,ctx['t'],c=H[mask])
                if pred.shape!=xt.shape:raise RuntimeError('not xstart fixed variance prediction')
                latent=ctx['inp'].reshape(-1,m.ae_dim).index_copy(0,flatids,pred).reshape_as(ctx['inp'])
                dec=ae.decode(latent.transpose(1,2))*sd+mu
                world=world_of(dec)
                if parity:check(world,recover_from_ric(dec.detach(),22),'world recovery',atol=8e-5)
                P=phys(world,x['g'],point)
                S=score(P)
                grads=None
                if grad:
                    grads=torch.autograd.grad(S,(emb,K,H,pred,txt,xt),allow_unused=False)
            return dict(E=emb.detach() if emb is not None else end,K=K.detach(),H=H.detach(),pred=pred.detach(),
                world=world.detach(),P={k:v.detach() for k,v in P.items()},score=num(S),grads=grads)
        b=forward(0,True,parity=True)
        if 'native_pred' in ctx:
            hp=check(b['H'][mask],ctx['native_h'],'native hidden replay',atol=1e-4,rtol=1e-4)
            pp=check(b['pred'],ctx['native_pred'],'native x0 replay',atol=1e-4,rtol=1e-4)
        else:hp=pp=None
        ep=a.epsilon
        plus=forward(ep);minus=forward(-ep)
        plus2=forward(ep/2);minus2=forward(-ep/2)
        full=forward(1);actual=forward(actual=True)
        end_err=check(full['pred'],actual['pred'],'integer edit parity',atol=1e-4,rtol=1e-4)
        check(full['world'],actual['world'],'integer world parity',atol=1e-4,rtol=1e-4)
        tangent={k:(plus[k]-minus[k])/(2*ep) for k in ('E','K','H','pred')}
        gE,gK,gH,gP,gT,gX=b['grads']
        derivative=dot(gE,delta)
        fd=(plus['score']-minus['score'])/(2*ep);fd2=(plus2['score']-minus2['score'])/ep
        chain=dict(E_exact=derivative,K_fd=dot(gK,tangent['K']),H_fd=dot(gH,tangent['H']),pred_fd=dot(gP,tangent['pred']))
        # Gradients are scalar VJPs, not Jacobian norms. Scale by RMS of
        # input for an explicitly defined random relative perturbation convention.
        normalized=dict(E=num(gE.norm())*rms(base),text=num(gT.norm())*rms(x['txt']),
                        noisy_latent=num(gX.norm())*rms(ctx['xt']))
        stage={k:dict(tangent_rms=rms(v),baseline_rms=rms(b[k]),relative_tangent_rms=rms(v)/max(rms(b[k]),1e-10),
                      discrete_delta_rms=rms(full[k]-b[k])) for k,v in tangent.items()}
        # FD resolution is needed because world scores can be small. Report
        # errors, never treat small unresolved numerical signs as reliable.
        tol=max(2e-5,0.10*max(abs(derivative),abs(fd),abs(fd2)))
        valid=all(np.isfinite([derivative,fd,fd2,*chain.values()])) and max(abs(derivative-fd),abs(derivative-fd2),*(abs(v-derivative) for v in chain.values()))<=tol
        change=e['alt']!=cpu(st)[0];target=w!=0
        Pdelta={k:full['P'][k]-b['P'][k] for k in b['P']}
        Pderiv={k:(plus['P'][k]-minus['P'][k])/(2*ep) for k in b['P']}
        touched=mask.repeat_interleave(4,dim=1)[0]
        outside=(~target)
        def ma(v,sel):return num(v[sel].abs().mean()) if sel.any() else None
        contralateral=torch.as_tensor(~change.any(axis=1),device=d)[:,None].expand_as(target)
        root=b['world'][0,:,0][:,[0,2]];ralt=full['world'][0,:,0][:,[0,2]]
        root_speed=lambda v:num(torch.diff(v,dim=0).norm(dim=-1).mean()*20)
        filename=f"{model}_{x['rec']['index']}_{ctx['name']}_{e['name']}.npz"
        np.savez_compressed(maps/filename,base_states=cpu(st)[0].astype(np.int8),alt_states=e['alt'],weight=cpu(w),
              mask=cpu(mask),**{f'base_{k}':cpu(v) for k,v in b['P'].items()},
              **{f'endpoint_delta_{k}':cpu(v) for k,v in Pdelta.items()},
              **{f'fd_tangent_{k}':cpu(v) for k,v in Pderiv.items()},
              world_delta=cpu(full['world']-b['world']),
              world_fd_tangent=cpu((plus['world']-minus['world'])/(2*ep)),
              embedding_gradient_norm_per_frame=cpu(gE.norm(dim=-1))[0],
              contact_token_delta_norm=cpu((full['K']-b['K']).norm(dim=-1)),
              hidden_token_delta_norm=cpu((full['H']-b['H']).norm(dim=-1)),
              pred_token_delta_norm=cpu((full['pred']-b['pred']).norm(dim=-1)))
        return dict(status='ok',model=model,index=x['rec']['index'],source=x['rec']['source'],context=ctx['name'],
            timestep_values=ctx['t'].unique().tolist(),kind=e['name'],metric=metric,point=point,
            edited_frames=int(change.sum()),target_masked_fraction=num(touched.expand_as(target)[target].float().mean()),
            score_base=b['score'],score_alt=full['score'],endpoint_effect=full['score']-b['score'],
            derivative=derivative,fd=fd,fd_half=fd2,chain=chain,fd_tolerance=tol,derivative_valid=bool(valid),
            stage=stage,relative_isotropic_vjp=normalized,
            actual_edit_relative_rms=rms(delta)/max(rms(base),1e-10),
            endpoint_target_abs=ma(Pdelta[metric],target),endpoint_outside_abs=ma(Pdelta[metric],outside),
            endpoint_other_foot_abs=ma(Pdelta[metric],contralateral),
            root_speed_base=root_speed(root),root_speed_alt=root_speed(ralt),
            world_delta_rms=rms(full['world']-b['world']),native_h_replay_max=hp,native_pred_replay_max=pp,
            discrete_replay_max=end_err,map=str(Path('maps')/filename))
    for model in models:
        m=c.generator(d).eval();m.encode_text=lambda x:x
        spec=manifest[model];ck=torch.load(spec['path'],map_location='cpu',weights_only=False)
        key='ema_trainable' if model=='J3_reference' else 'model'
        inc=m.load_state_dict(ck[key],strict=False)
        if inc.unexpected_keys or (key=='model' and any(not k.startswith('clip_model.') for k in inc.missing_keys)):
            raise RuntimeError(str(inc))
        (out/f'{model}_load.json').write_text(json.dumps(dict(key=key,missing=inc.missing_keys,unexpected=inc.unexpected_keys),indent=2))
        del ck;m.requires_grad_(False);gc.collect()
        assert m.DiffMLPs.prediction=='xstart'
        for j,x in enumerate(chosen):
            edits=interventions(cpu(x['st'])[0],j)
            allcontexts=list(teacher_contexts(m,x))
            if j<a.native_count:allcontexts+=native_contexts(m,x)
            for ctx in allcontexts:
                for e in edits:
                    # Measure the same moves even when unmasked; report coverage.
                    # A native local response can be constrained by committed tokens.
                    row=run_case(m,x,ctx,e,model)
                    emit(row)
                    print(model,x['rec']['index'],ctx['name'],e['name'],
                           'VJP',round(row['derivative'],7),'delta',round(row['endpoint_effect'],7),
                           'FD pass',row['derivative_valid'],flush=True)
            if not edits:emit(dict(status='skip',reason='no qualifying state episodes',model=model,index=x['rec']['index'],source=x['rec']['source']))
        del m;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    rows=[json.loads(s) for s in log.read_text().splitlines()]
    groups=collections.defaultdict(list)
    for r in rows:
        if r['status']=='ok':groups[(r['model'],r['context'],r['kind'])].append(r)
    summary=[]
    for (model,context,kind),rs in sorted(groups.items()):
        # Each row is one source, one edit type, one context. No pooled frame
        # pseudoreplication; do not aggregate effects across different units.
        ok=[r for r in rs if r['derivative_valid']]
        med=lambda arr:float(np.median(arr)) if len(arr) else None
        summary.append(dict(model=model,context=context,kind=kind,units={'height':'m','speed':'m/s','pitch':'rad'}[rs[0]['metric']],
            N=len(rs),N_fd_valid=len(ok),derivative_median=med([r['derivative'] for r in ok]),
            derivative_positive_resolved=sum(r['derivative']>r['fd_tolerance'] for r in ok),
            derivative_negative_resolved=sum(r['derivative']< -r['fd_tolerance'] for r in ok),
            endpoint_effect_median=med([r['endpoint_effect'] for r in rs]),
            endpoint_positive=sum(r['endpoint_effect']>0 for r in rs),
            target_masked_fraction_median=med([r['target_masked_fraction'] for r in rs]),
            endpoint_target_abs_median=med([r['endpoint_target_abs'] for r in rs]),
            endpoint_outside_abs_median=med([r['endpoint_outside_abs'] for r in rs]),
            stage_relative_tangent_medians={k:med([r['stage'][k]['relative_tangent_rms'] for r in rs]) for k in ('E','K','H','pred')},
            root_speed_delta_median=med([r['root_speed_alt']-r['root_speed_base'] for r in rs])))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(f'Wrote {len(rows)} cases, {len(summary)} groups to {out}',flush=True)

if __name__=='__main__':main()
