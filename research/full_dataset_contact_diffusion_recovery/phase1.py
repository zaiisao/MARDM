"""Bounded matched-objective and fresh-AdamW diagnostic. No persistent training."""
import copy,json,time,math
import numpy as np
import torch
from research.full_dataset_contact_diffusion_recovery.common import *
from models.MARDM import sample_training_mask
from models.nelbo import continuous_token_vlb,reduce_sequence_vlb
from utils.train_utils import get_mask_subset_prob,lengths_to_mask

def group(name):
    if 'ordered_state_projection' in name:return 'ordered_state'
    if 'contact_cross_attn' in name:return 'contact_attention'
    if 'contact_adapter' in name:return 'contact_embedding'
    if name.startswith('DiffMLPs'):return 'diffusion_head'
    return 'other'
def context(m,z,l,txt,g,st):
    B,T,D=z.shape;valid,mask=sample_training_mask(l,T)
    mr=get_mask_subset_prob(mask,0.1)
    inp=torch.where(mr[...,None],torch.randn_like(z),z)
    mm=get_mask_subset_prob(mask & ~mr,0.88)
    inp=torch.where(mm[...,None],m.mask_latent.expand(B,T,-1),inp)
    c=m.contact_tokens(g,st,~valid)
    h=m.forward(inp,txt,~valid,contact=c)
    return z[mask].detach(),h[mask],torch.arange(B,device=z.device)[:,None].expand(B,T)[mask]
def objectives(m,target,h,ids,t,noise,B):
    diff=m.DiffMLPs.train_diffusion
    xt=diff.q_sample(target,t,noise=noise)
    pred=m.DiffMLPs.net(xt,t,c=h)
    sq=(pred-target).square().mean(-1)
    vlb=continuous_token_vlb(target,xt,pred,t,diff)
    # Canonical VLB sums feature dimensions and tokens, multiplies by T.
    # Normalized VLB divides by feature count and T for scale isolation.
    return {'native_mean':sq.mean(),
      'native_sequence':torch.zeros(B,device=sq.device).scatter_add_(0,ids,sq*target.shape[-1]).mean(),
      'vlb_mean':vlb.mean()/target.shape[-1],
      'canonical_vlb':reduce_sequence_vlb(vlb,ids,B,1,diff.num_timesteps)[0]},pred

def gradstats(names,grads):
    sums={}
    for (name,_),v in zip(names,grads):
        if v is None:continue
        k=group(name);sums[k]=sums.get(k,0.)+float(v.detach().square().sum())
    return {k:math.sqrt(v) for k,v in sums.items()}
def cosine(names,ga,gb):
    sums={}
    for (name,_),a,b in zip(names,ga,gb):
        if a is None or b is None:continue
        k=group(name);v=torch.stack((a.detach().square().sum(),b.detach().square().sum(),(a.detach()*b.detach()).sum()))
        sums[k]=sums.get(k,torch.zeros_like(v))+v
    return {k:float(v[2]/(v[0]*v[1]).sqrt().clamp_min(1e-20)) for k,v in sums.items()}
def main():
    start=time.time();torch.set_num_threads(2);seed();verify();d='cuda:0'
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen(d)
    train=Adapter(tr,emb,teacher,ae,mu,sd,d);val=Adapter(va,emb,teacher,ae,mu,sd,d)
    # Fixed short examples bound the production physical backward memory.
    items=[x for x in entries(tr) if 32<=x[3]-x[2]<=80]
    vi=[x for x in entries(va) if 32<=x[3]-x[2]<=80]
    batch=train.batch(items[:2]);vb=val.batch(vi[:2])
    m=generator(d).eval()
    names=[(n,p) for n,p in m.named_parameters() if p.requires_grad];params=[p for _,p in names]
    z,l,txt,g,st,_,_=batch;z=z.transpose(1,2)
    target,h,ids=context(m,z,l,txt,g,st)
    eps=torch.randn_like(target);results={'mode':'eval dropout disabled; fresh AdamW; no optimizer moments from P0','timesteps':{},'updates':{}}
    for ti in (0,12,25,49):
        ts=torch.full((len(target),),ti,device=d,dtype=torch.long)
        losses,_=objectives(m,target,h,ids,ts,eps,len(l))
        gs=[]
        for key in ('native_mean','canonical_vlb'):
            gs.append(torch.autograd.grad(losses[key],params,retain_graph=True,allow_unused=True))
        if ti==25:native25=[None if v is None else v.detach().clone() for v in gs[0]]
        results['timesteps'][str(ti)]={'losses':{k:float(v.detach()) for k,v in losses.items()},
          'gradient_norms':{k:gradstats(names,v) for k,v in zip(('native','vlb'),gs)},
          'cosine':cosine(names,*gs)}
        del gs,losses
    # Production physical estimator, using the same frozen posterior paths.
    original_encode=m.encode_text
    m.encode_text=lambda _:txt
    phys=m.differentiable_physics_proxy(batch[0],None,l,decoder=ae.decode,mean=mu,std=sd,
        geometry=g,contact_states=st,contact_calibration={k:float(v) for k,v in teacher.scales().items()},
        sequence_t=torch.full((len(l),),25,device=d))
    gp=torch.autograd.grad(phys[1],params,allow_unused=True)
    results['physical']={'nll':float(phys[1].detach()),'gradient_norms':gradstats(names,gp),
       'estimator':'production differentiable_physics_proxy, full mask, DDIM t->0->clean'}
    m.encode_text=original_encode
    results['physical']['cosine_vs_native_t25']=cosine(names,native25,gp)
    del gp,phys,native25
    # Restore exact same parameters and fresh optimizer for every counterfactual.
    initial=[p.detach().cpu().clone() for p in params]
    ts=torch.arange(len(target),device=d)%m.DiffMLPs.train_diffusion.num_timesteps
    # Uniform random timesteps with a fixed seed, shared across objectives.
    ts=torch.randint(m.DiffMLPs.train_diffusion.num_timesteps,(len(target),),device=d)
    def val_adv():
        with torch.no_grad():
            vz,vl,vt,vg,vs,*_=vb;vz=vz.transpose(1,2)
            torch.manual_seed(123456)
            vtgt,vh,vid=context(m,vz,vl,vt,vg,vs)
            te=torch.full((len(vtgt),),25,device=d,dtype=torch.long);ne=torch.randn_like(vtgt)
            lc,_=objectives(m,vtgt,vh,vid,te,ne,len(vl))
            torch.manual_seed(123456)
            _,sh,_=context(m,vz,vl,vt,vg,vs.roll(2,dims=-1))
            ls,_=objectives(m,vtgt,sh,vid,te,ne,len(vl))
            return float(ls['native_mean']-lc['native_mean'])
    results['validation_advantage_before']=val_adv()
    for key in ('native_mean','native_sequence','vlb_mean','canonical_vlb'):
        for p,old in zip(params,initial):p.data.copy_(old)
        opt=torch.optim.AdamW(params,lr=5e-5,betas=(.9,.99),weight_decay=0.)
        # Rebuild context with the same random mask and dropout settings.
        torch.manual_seed(4567)
        tgt,hh,ii=context(m,z,l,txt,g,st)
        tt=torch.randint(m.DiffMLPs.train_diffusion.num_timesteps,(len(tgt),),device=d)
        noise=torch.randn_like(tgt)
        ls,_=objectives(m,tgt,hh,ii,tt,noise,len(l))
        opt.zero_grad(set_to_none=True);ls[key].backward()
        norms=gradstats(names,[p.grad for p in params])
        total=float(torch.nn.utils.clip_grad_norm_(params,1.0))
        opt.step()
        alloc={};deltas=[]
        for (name,p),old in zip(names,initial):
            delta=p.detach()-old.to(d);k=group(name)
            deltas.append(delta)
            alloc[k]=alloc.get(k,0.)+float(delta.square().sum())
        if key=='native_mean':native_delta=[v.clone() for v in deltas]
        update_cos=cosine(names,deltas,native_delta)
        grad_cos=cosine(names,deltas,[None if p.grad is None else -p.grad for p in params])
        results['updates'][key]={'update_cosine_vs_native':update_cos,'update_cosine_vs_negative_gradient':grad_cos,'loss':float(ls[key].detach()),'gradient_norms':norms,
           'unclipped_norm':total,'clip_factor':min(1.,1./max(total,1e-30)),
           'update_norms':{k:math.sqrt(v) for k,v in alloc.items()},'validation_advantage':val_adv()}
        del opt,ls,deltas
    results['seconds']=time.time()-start
    (OUT/'phase1.json').write_text(json.dumps(results,indent=2)+'\n')
    print('Phase I complete',results['seconds'],flush=True)
if __name__=='__main__':main()
