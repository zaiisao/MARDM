"""Read-only parameter and world directional derivatives of the production losses."""
import argparse,json
from unittest.mock import patch
import numpy as np
import torch
from models.MARDM import MARDM
import models.MARDM as mardm_module
from utils.motion_process import recover_from_ric
from .common import Context,OUT,VARIANTS,LAM
from .landscape import split_velocity, perturb

def grads(loss,inputs,retain=True):
    if not loss.requires_grad:return [None]*len(inputs)
    return torch.autograd.grad(loss,inputs,retain_graph=retain,allow_unused=True)

def dot(a,b):
    return sum(float((x.detach().float()*y.detach().float()).sum()) for x,y in zip(a,b) if x is not None and y is not None)

def norm(a):return max(0,dot(a,a))**.5

def projected(d,others):
    d=d.detach()
    if not others:return d
    G=torch.stack([torch.stack([(x*y).sum() for y in others]) for x in others])
    rhs=torch.stack([(x*d).sum() for x in others])
    coef=torch.linalg.pinv(G.double()).to(d.dtype)@rhs
    return d-sum(c*x for c,x in zip(coef,others))

def unit(d):
    return d/d.norm().clamp_min(1e-12)

def motion_directions(w,wm):
    # Root translation moves every joint together. Relative foot direction
    # follows the same two-link IK displacement construction as the landscape.
    wd=w.detach()
    root=torch.zeros_like(wd[:,0])
    root[:,[0,2]]=-(wd[:,0,[0,2]]-wd[:1,0,[0,2]])
    root=root[:,None,:].expand_as(wd)
    h=1e-3
    plus,_=perturb(wd,1.,1.+h);minus,_=perturb(wd,1.,1.-h)
    relative=-(plus-minus)/(2*h)
    dr,df,db,ds=[grads(wm[k],[w])[0] for k in ('root','relative','body','stick')]
    ds=torch.zeros_like(w) if ds is None else ds
    return dict(root_reduction=unit(root),relative_reduction=unit(relative),
       coordination=-unit(projected(ds,[dr,df,db])),
       movement_neutral_stick=unit(projected(root,[dr,df,db,ds])))

def world_terms(ctx,w,g,st,lens):
    sc=ctx.teacher.scales()
    t=ctx.m.contact_sticking_residual(w[None],g.reshape(1,2,6),st[None],lens,
                  contact_calibration=sc,return_terms=True)
    v,_,_=split_velocity(w,g,st,sc)
    return dict(height=t['height_nll'].mean(),pitch=t['pitch_nll'].mean(),**v)

def world_metrics(w,g,st,sc):
    from .landscape import split_velocity, perturb
    _,speed,cl=split_velocity(w,g,st,sc)
    root=torch.diff(w[:,0],dim=0)[:,[0,2]]*20
    feet=w[:,[7,8]]-w[:,0,None,:]
    rel=torch.diff(feet,dim=0)*20
    body=torch.diff(w,dim=0)*20
    stick=speed[cl==1] if False else speed # explicit class below
    from models.foot_contact.semantics import STICK
    stick=speed[cl==STICK]
    return dict(root=root.square().sum(-1).mean(),relative=rel.square().sum(-1).mean(),
        body=body.square().sum(-1).mean(),stick=stick.square().mean() if stick.numel() else speed.square().mean()*0)

def native_control(ctx,b,t,ratio,seed):
    # Native MARDM loss with a controlled valid-token mask and fixed diffusion t.
    diffusion=ctx.m.DiffMLPs.train_diffusion
    old=diffusion.training_losses
    original_mask=mardm_module.sample_training_mask
    def mask(lens,l,non_pad_mask=None):
        valid=non_pad_mask
        scores=torch.rand(valid.shape,device=valid.device).masked_fill(~valid,2)
        ranks=scores.argsort(1).argsort(1)
        count=(lens.float()*ratio).ceil().long().clamp_min(1)
        chosen=(ranks<count[:,None])&valid
        return valid&~chosen,chosen
    def loss(model,x_start,tt,model_kwargs=None,noise=None):
        return old(model,x_start,torch.full_like(tt,t),model_kwargs,noise)
    torch.manual_seed(seed)
    with patch.object(mardm_module,'sample_training_mask',side_effect=mask),patch.object(diffusion,'training_losses',side_effect=loss):
        z,l,txt,g,st,*_=b
        return MARDM.forward_loss(ctx.m,z,txt,l,geometry=g,contact_states=st,diffusion_objective='native')

def adam_direction(ctx,gs,ck):
    # Algebraic next AdamW update, no optimizer.step or parameter mutation.
    state=ck['optimizer'];group=state['param_groups'][0]
    clip=min(1.,group.get('max_norm',1.)/(norm(gs)+1e-6))
    beta1,beta2=group['betas'];eps=group['eps'];lr=group['lr']
    updates=[]
    for p,g,key in zip(ctx.params,gs,group['params']):
        if g is None:updates.append(None);continue
        g=g.detach()*clip;s=state['state'].get(key,{})
        m=s.get('exp_avg');v=s.get('exp_avg_sq');step=int(s.get('step',0))+1
        m=(m.to(g.device) if m is not None else torch.zeros_like(g))*beta1+(1-beta1)*g
        v=(v.to(g.device) if v is not None else torch.zeros_like(g))*beta2+(1-beta2)*g.square()
        updates.append(-lr*(m/(1-beta1**step))/((v/(1-beta2**step)).sqrt()+eps))
    return updates

def run(ctx,variant,i,t,ratio,ck):
    b=ctx.batch(i);z,l,txt,g,st,raw,lens=b
    native=native_control(ctx,b,t,ratio,71000+i)
    torch.manual_seed(72000+i)
    captured={}
    def decode(x):
        captured['latent']=x
        captured['decoded']=ctx.ae.decode_for_valid_lengths(x,l)
        return captured['decoded']
    pred,_,met,_=ctx.m.differentiable_physics_proxy(z,txt,l,decoder=decode,mean=ctx.mu,std=ctx.sd,
        geometry=g,contact_states=st,contact_calibration=ctx.teacher.scales(),
        sequence_t=torch.tensor([t],device=ctx.d))
    world=recover_from_ric(pred*ctx.sd+ctx.mu,22)[0]
    L=int(lens[0]);world=world[:L];gg=g[0];ss=st[0,:,:L]
    terms=world_terms(ctx,world,gg,ss,lens)
    combined=native+LAM*sum(terms.values())
    losses=dict(native=native,**terms,combined=combined)
    metrics=world_metrics(world,gg,ss,ctx.teacher.scales())
    mg={k:grads(v,ctx.params) for k,v in metrics.items()}
    inputs=[world,captured['decoded'],captured['latent']]+ctx.params
    results={}
    for key,loss in losses.items():
        gs=grads(loss,inputs)
        pg=gs[3:]
        groups={'output':[],'contact':[],'other':[]}
        for (n,_),v in zip(ctx.named,pg):
            group='contact' if 'contact_embed' in n else 'output' if 'final_layer' in n else 'other'
            groups[group].append(v)
        entry=dict(loss=float(loss.detach()),world_norm=norm(gs[:1]),decoded_norm=norm(gs[1:2]),
            latent_norm=norm(gs[2:3]),parameter_norm=norm(pg),
            groups={k:norm(v) for k,v in groups.items()},
            predicted_metric_change_unit_gradient={k:-dot(v,pg) for k,v in mg.items()})
        if key=='native':
            entry['note']='Native token MSE has no decoded-world graph; world norms are zero by construction.'
        if key=='combined' and variant.endswith('raw'):
            upd=adam_direction(ctx,pg,ck)
            entry['adam_next_update_norm']=norm(upd)
            entry['adam_predicted_metric_change']={k:dot(v,upd) for k,v in mg.items()}
            entry['sgd_same_lr_predicted_metric_change']={k:-2e-5*dot(v,pg) for k,v in mg.items()}
        results[key]=entry
        del gs,pg
    # World-space directional derivatives with centered finite differences.
    w=world.detach().requires_grad_(True)
    wt=world_terms(ctx,w,gg,ss,lens)
    wm=world_metrics(w,gg,ss,ctx.teacher.scales())
    directions=motion_directions(w,wm)
    fd={}
    for name,d in directions.items():
        d=d.detach();entry={}
        for key,loss in wt.items():
            grad=grads(loss,[w])[0];analytic=float((grad*d).sum()) if grad is not None else 0.
            h=1e-3
            with torch.no_grad():
                plus=world_terms(ctx,w+h*d,gg,ss,lens)[key]
                minus=world_terms(ctx,w-h*d,gg,ss,lens)[key]
            entry[key]=dict(analytic=analytic,finite_difference=float((plus-minus)/(2*h)))
        entry['metric_derivatives']={k:float((grads(v,[w])[0]*d).sum()) for k,v in wm.items()}
        fd[name]=entry
    return dict(source=ctx.panel[i]['source'],variant=variant,timestep=t,native_mask_ratio=ratio,
        physical_mask_ratio=1.,losses=results,world_directions=fd)

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0')
    p.add_argument('--refresh',action='store_true');p.add_argument('--variants',default=','.join(VARIANTS));p.add_argument('--sources',default='0,8,20,36')
    a=p.parse_args();ctx=Context(a.device);dest=OUT/'direction_results';dest.mkdir(exist_ok=True)
    for variant in a.variants.split(','):
        ck=ctx.load(variant)
        for i in map(int,a.sources.split(',')):
            for t in (5,25,45):
                for ratio in (.5,1.):
                    f=dest/f'{variant}_{i:03d}_{t:02d}_{ratio}.json'
                    if f.exists() and not a.refresh:continue
                    row=run(ctx,variant,i,t,ratio,ck)
                    tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(row,allow_nan=False)+'\n');tmp.replace(f)
                    print(f.name,flush=True)
if __name__=='__main__':main()
