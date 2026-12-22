"""One reconstruction-only velocity adaptation followed by matched 25-step arms."""
import argparse,contextlib,json,math,re
from pathlib import Path
import torch
from models.MARDM import MARDM
from models.derived_nll import derived_nll
from models.root_velocity_oracle import enforce_root_velocity,root_velocity
from physmard_direct_profile import sha256,verify_dependencies
from research.upstream_aligned_continuation.run import (
    Setup,schedule,load_semantic,atomic,write,PANEL,CACHE,DATA)
from research.complete_root_velocity_oracle.common import batch_train,panel_batches
from research.complete_root_velocity_oracle.conditioning import teacher_check,verify_generation
from research.complete_root_velocity_oracle.evaluation import evaluate
from physmard_coupling_probe import grads,actual_first_delta,norm

BASE=Path('research/oracle_root_velocity_training/results/checkpoint_manifest.json')

def load_start(s):
    man=json.loads(BASE.read_text())
    assert sha256(man['path'])==man['sha256']
    ck=torch.load(man['path'],map_location='cpu',weights_only=False)
    assert ck['names']==s.names and ck['step']==25
    with torch.no_grad():
        for p,v in zip(s.params,ck['raw']):p.copy_(v)
    return man

def loss_for(s,b):
    z,l,txt,g,st,lens,v=b
    return derived_nll(s.m,z,txt,l,g,st,decoder=lambda x:s.ae.decode_for_valid_lengths(x,l),
        mean=s.mu,std=s.sd,scales=s.teacher.scales(),root_velocity=v)

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--adapted-run',type=Path);a=p.parse_args()
    d=torch.device(a.device)
    if d.type!='cuda' or d.index is None or not torch.cuda.is_available():raise RuntimeError('CUDA required')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    verify_dependencies([DATA/'Mean.npy',DATA/'Std.npy',CACHE/'caption_embs.pt',
        Path('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar')])
    s=Setup(d,0.);s.mode();base=load_start(s)
    val=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    semantic=load_semantic(d);batches=schedule(s.tr,2,16)
    cfg=dict(base=base,branch='research/complete-root-velocity-oracle',
        velocity='world root x/z difference / 0.05, destination indexed; v[0]=0',
        adaptation=dict(updates=250,lr=2e-4,trainable='velocity_embed.weight only',
                        batch=16,clip=1.,seed_base=53000,offset=2000),
        continuation=dict(updates=25,lr=2e-5,betas=[.9,.99],weight_decay=0.,clip=1.,
                          ema=.999,offset=2964,seed_base=13407),
        physical='original derived independent Gaussian, coefficient 1, enforced horizontal translation',
        caveat='Externally enforced decoded root differs from latent reconstruction target; not an exact conditional ELBO.',
        device=str(d),gate='See conditioning.py; must pass before either continuation.')
    write(out/'config.json',cfg)
    b=batch_train(s,batches[2000],53001)
    z,l,txt,g,st,lens,v=b
    s.m.eval()
    with torch.no_grad(),torch.random.fork_rng(devices=[d.index]):
        torch.manual_seed(771);torch.cuda.manual_seed_all(771)
        old=MARDM.forward_loss(s.m,z,txt,l,geometry=g,contact_states=st,return_prediction=True,return_vlb=True)
        s.m.DiffMLPs.net.enable_root_velocity()
        torch.manual_seed(771);torch.cuda.manual_seed_all(771)
        new=MARDM.forward_loss(s.m,z,txt,l,geometry=g,contact_states=st,
            root_velocity=v,return_prediction=True,return_vlb=True)
        for x,y in zip(old,new):torch.testing.assert_close(x,y,rtol=0,atol=0)
        world=torch.randn(2,16,22,3,device=d);vel=torch.randn(2,16,2,device=d);vel[:,0]=0
        fixed=enforce_root_velocity(world,vel)
        torch.testing.assert_close(root_velocity(fixed)[:,1:],vel[:,1:],rtol=1e-5,atol=2e-5)
    del old,new,b,z,l,txt,g,st,lens,v
    write(out/'initial_parity.json',dict(exact_prediction_loss_parity=True,root_contract=True))
    vp=s.m.DiffMLPs.net.velocity_embed.weight
    if a.adapted_run is not None:
        source=a.adapted_run
        verification=json.loads((source/'conditioning_verification_01000.json').read_text())
        if not verification['passed']:raise RuntimeError('Adapted conditioning gate failed')
        ck=torch.load(source/'velocity_01000.pt',map_location=d,weights_only=False)
        with torch.no_grad():vp.copy_(ck['velocity_weight'])
        write(out/'adapted_provenance.json',dict(path=str(source/'velocity_01000.pt'),
            sha256=sha256(source/'velocity_01000.pt'),verification=str(source/'conditioning_verification_01000.json')))
    else:
        for p in s.params:p.requires_grad_(False)
        vp.requires_grad_(True);s.mode()
        opt=torch.optim.AdamW([vp],lr=2e-4,betas=(.9,.99),weight_decay=0.)
        curve={'0':teacher_check(s,val)}
        for step in range(1,251):
            torch.manual_seed(53000+step);torch.cuda.manual_seed_all(53000+step)
            z,l,txt,g,st,lens,v=batch_train(s,batches[2000+step-1],53000+step)
            opt.zero_grad(set_to_none=True)
            *_,loss=MARDM.forward_loss(s.m,z,txt,l,geometry=g,contact_states=st,
                root_velocity=v,return_prediction=True,return_vlb=True)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite adaptation loss')
            loss.backward()
            gn=float(torch.nn.utils.clip_grad_norm_([vp],1.,error_if_nonfinite=True));opt.step()
            with (out/'adaptation_log.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=step,reconstruction=float(loss.detach()),gradient_norm=gn))+'\n')
            if step in (25,100,250):
                curve[str(step)]=teacher_check(s,val)
                atomic(dict(step=step,velocity_weight=vp.detach().cpu()),out/f'velocity_{step:05d}.pt')
                write(out/'conditioning_curve.json',curve)
                print('adaptation',step,flush=True)
        verification=verify_generation(s,val)
        write(out/'conditioning_verification.json',verification)
        if not verification['passed']:
            write(out/'outcome.json',dict(physics_started=False,reason='Conditioning gate failed'))
            print('Conditioning gate failed; physics not started',flush=True);return
    # Fresh matched optimizers, identical adapted starting weights and stochastic draws.
    s.mode()
    for p in s.params:p.requires_grad_(True)
    params=s.params+[vp]
    initial=[p.detach().cpu().clone() for p in params]
    names=s.names+['DiffMLPs.net.velocity_embed.weight']
    moving={r['source'] for r in json.loads(PANEL.read_text())['rows']
        if re.search(r'walk|run|jog|jump|hop|slide|shuffle|dance|stroll|turn',r['caption'],re.I)}
    write(out/'moving_sources.json',sorted(moving))
    def panel(arm,step,kind,ema):
        path=out/arm/f'{step:05d}_{kind}.json.gz'
        saved=None
        if kind=='ema':
            saved=[p.detach().clone() for p in params]
            with torch.no_grad():
                for p,vv in zip(params,ema):p.copy_(vv)
        try:
            evaluate(s,val,semantic,path,out/arm/f'{step:05d}_{kind}_vis')
        finally:
            if saved is not None:
                with torch.no_grad():
                    for p,vv in zip(params,saved):p.copy_(vv)
            s.mode()
    # Frozen first-batch gradients and real AdamW deltas on disposable copies.
    from research.oracle_root_velocity.probe import measure,components
    torch.manual_seed(13408);torch.cuda.manual_seed_all(13408)
    b=batch_train(s,batches[2964],13408)
    diag={}
    for label in ('reconstruction','physics','combined'):
        torch.manual_seed(13408);torch.cuda.manual_seed_all(13408)
        total,t=loss_for(s,b)
        loss=total if label=='combined' else t['reconstruction' if label=='reconstruction' else 'physical']
        gg=grads(loss,params)
        diag[label]=dict(norm=norm(gg))
        if label!='physics':
            delta,gn,clip=actual_first_delta(params,gg,d)
            saved=[p.detach().cpu().clone() for p in params]
            try:
                with torch.no_grad():
                    for p,vv,dd in zip(params,saved,delta):
                        p.copy_(vv if dd is None else vv+dd)
                # Same draw is reset below for both disposable updates.
                torch.manual_seed(13408);torch.cuda.manual_seed_all(13408)
                with torch.no_grad():
                    _,tt=loss_for(s,b)
                diag[label]['after']={k:float(tt[k]) for k in
                    ('reconstruction','physical','height','pitch','velocity','penetration')}
            finally:
                with torch.no_grad():
                    for p,vv in zip(params,saved):p.copy_(vv)
            del delta,saved
        del gg,total,t,loss
    write(out/'frozen_gradient_adamw.json',diag)
    del b
    for arm in ('reconstruction','physics'):
        folder=out/arm;folder.mkdir(exist_ok=True)
        with torch.no_grad():
            for p,vv in zip(params,initial):p.copy_(vv)
        opt=torch.optim.AdamW(params,lr=2e-5,betas=(.9,.99),weight_decay=0.)
        ema=[p.detach().clone() for p in params]
        panel(arm,0,'raw',ema);panel(arm,0,'ema',ema)
        for step in range(1,26):
            torch.manual_seed(13407+step);torch.cuda.manual_seed_all(13407+step)
            b=batch_train(s,batches[2964+step-1],13407+step)
            opt.zero_grad(set_to_none=True)
            total,t=loss_for(s,b)
            loss=t['reconstruction'] if arm=='reconstruction' else total
            row=dict(step=step,**{k:float(t[k].detach()) for k in
                ('reconstruction','native_mse','physical','height','pitch','velocity','penetration')})
            loss.backward()
            row['gradient_norm']=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            opt.step()
            with torch.no_grad():
                torch._foreach_mul_(ema,.999);torch._foreach_add_(ema,[p.detach() for p in params],alpha=.001)
            with (folder/'train_log.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            del total,t,loss,b
            if step in (1,5,10,25):
                for kind in ('raw','ema'):panel(arm,step,kind,ema)
            print(arm,step,flush=True)
        ck=folder/'step_00025.pt'
        atomic(dict(names=names,raw=[p.detach().cpu() for p in params],
            ema=[v.cpu() for v in ema],step=25,objective=arm),ck)
        write(folder/'checkpoint_manifest.json',dict(path=str(ck),sha256=sha256(ck),step=25))
        del opt,ema
    write(out/'outcome.json',dict(physics_started=True,completed=True,updates_per_arm=25))

if __name__=='__main__':main()
