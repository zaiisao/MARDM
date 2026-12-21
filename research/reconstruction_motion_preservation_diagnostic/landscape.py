"""Controlled displacement landscapes; no optimizer or persistent parameter updates."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from models.MARDM import MARDM
from models.foot_contact.semantics import classify_contact_transitions, STICK, SLIDE, support_indices
from models.foot_contact.geometry import support_point_positions
from utils.motion_process import recover_from_ric, recover_root_rot_pos, qrot
from .common import Context, OUT, LAM, VARIANTS
from research.canonical_physics_continuation.train import physical

GRID=(0.,.25,.5,.75,1.,1.25,1.5)

def world_to_ric(world, template):
    # Preserve the original heading trajectory and invert recover_from_ric.
    out=template.clone()
    q,_=recover_root_rot_pos(template)
    root=world[...,0,:]
    delta=root[...,1:,[0,2]]-root[...,:-1,[0,2]]
    v=world.new_zeros(root.shape[:-2]+(root.shape[-2]-1,3))
    v[...,0]=delta[...,0];v[...,2]=delta[...,1]
    local_v=qrot(q[...,1:,:],v)
    out[...,:-1,1]=local_v[...,0];out[...,:-1,2]=local_v[...,2]
    out[...,3]=root[...,1]
    rel=world[...,1:,:].clone()
    rel[...,0]-=root[...,None,0];rel[...,2]-=root[...,None,2]
    local=qrot(q[...,None,:].expand(rel.shape[:-1]+(4,)),rel)
    out[...,4:67]=local.reshape(out.shape[:-1]+(63,))
    return out

def perturb(w,alpha,beta):
    # Horizontal root displacement scales the entire body. Foot targets scale
    # root-relative XYZ displacements; knee IK preserves lengths when reachable.
    root=w[:,0]
    rd=root-root[:1]
    shift=torch.zeros_like(rd);shift[:,[0,2]]=(alpha-1)*rd[:,[0,2]]
    out=w+shift[:,None,:]
    unreachable=[]
    for hip,knee,ankle,toe in ((1,4,7,10),(2,5,8,11)):
        rel=w[:,ankle]-root
        change=(beta-1)*(rel-rel[:1])
        target=out[:,ankle]+change
        out[:,toe]=out[:,toe]+change
        out[:,ankle]=target
        h=out[:,hip]
        a=(w[:,knee]-w[:,hip]).norm(dim=-1)
        b=(w[:,ankle]-w[:,knee]).norm(dim=-1)
        axis=target-h;dist=axis.norm(dim=-1).clamp_min(1e-8)
        unit=axis/dist[:,None]
        along=(a.square()-b.square()+dist.square())/(2*dist)
        height=(a.square()-along.square()).clamp_min(0).sqrt()
        bend=(w[:,knee]-w[:,hip])
        bend=bend-(bend*unit).sum(-1,keepdim=True)*unit
        bend=bend/bend.norm(dim=-1,keepdim=True).clamp_min(1e-8)
        out[:,knee]=h+along[:,None]*unit+height[:,None]*bend
        unreachable.append(((dist>a+b+1e-5)|(dist<(a-b).abs()-1e-5)).float().mean())
    return out,torch.stack(unreachable).mean()

def bone_lengths(w):
    pairs=((0,1),(0,2),(1,4),(2,5),(4,7),(5,8),(7,10),(8,11),
           (0,3),(3,6),(6,9),(9,12),(9,13),(9,14),(12,15),(13,16),
           (14,17),(16,18),(17,19),(18,20),(19,21))
    return torch.stack([(w[:,i]-w[:,j]).norm(dim=-1) for i,j in pairs],-1)

def split_velocity(w,g,st,sc):
    # Exactly the production constant-variance transition likelihood.
    ankle=w[:,[7,8]].transpose(0,1);toe=w[:,[10,11]].transpose(0,1)
    pts=support_point_positions(ankle,toe,g.reshape(2,6))
    ix=support_indices(st[:,1:])[...,None,None].expand(-1,-1,1,3)
    vel=(pts[:,1:].gather(2,ix)-pts[:,:-1].gather(2,ix)).squeeze(2)[...,[0,2]]/0.05
    cl=classify_contact_transitions(st[:,:-1],st[:,1:])
    import math
    out={}
    for key,mask,scale in (('stick',cl==STICK,sc['stick_speed_sd']),
                           ('slide',cl==SLIDE,sc['slide_speed_sd']),
                           ('free',(cl!=STICK)&(cl!=SLIDE),sc['free_speed_sd'])):
        sd=torch.as_tensor(scale,device=w.device)
        nll=(.5*(vel/sd).square()+sd.log()+.5*math.log(2*math.pi)).sum(-1)
        out[key]=nll[mask].sum()
    return out,vel.norm(dim=-1),cl

def capture_native(ctx,b,seed):
    # Capture the exact native masked-token xstart prediction and targets.
    # The later intervention adds an encoded displacement to these predictions
    # while holding native mask, noisy inputs, targets and conditioning fixed.
    diffusion=ctx.m.DiffMLPs.train_diffusion
    original=diffusion.training_losses;captures=[]
    def call(model,x_start,t,model_kwargs=None,noise=None):
        def wrapped(x,tt,**kw):
            pred=model(x,tt,**kw);captures.append((x_start.detach(),pred.detach()))
            return pred
        return original(wrapped,x_start,t,model_kwargs,noise)
    torch.manual_seed(seed)
    with patch.object(diffusion,'training_losses',side_effect=call):
        z,l,txt,g,st,*_=b
        loss=MARDM.forward_loss(ctx.m,z,txt,l,geometry=g,contact_states=st,diffusion_objective='native')
    target,pred=captures[0]
    tokens=b[0][0,:,:int(b[1][0])].T
    ids=torch.cdist(target,tokens).argmin(-1)
    exact=(target-tokens[ids]).abs().max()
    if exact>1e-5:raise RuntimeError('native token mapping failed')
    if not torch.allclose((pred-target).square().mean(),loss,rtol=1e-4,atol=1e-6):
        raise RuntimeError('native objective is not plain xstart MSE')
    return target,pred,ids,float(loss)

@torch.no_grad()
def source(ctx,i,variant):
    b=ctx.batch(i);z,l,txt,g,st,raw,lens=b
    L=int(lens[0]);T=int(l[0]);st=st[0,:,:L];g=g[0]
    if variant=='recorded':
        ric=raw[0,:L];base_z=z
    else:
        ctx.load(variant)
        torch.manual_seed(62000+i)
        t=torch.full((1,),25,device=ctx.d,dtype=torch.long)
        decoded,*_=physical(ctx.m,b,ctx.ae,ctx.mu,ctx.sd,ctx.teacher,sequence_t=t)
        ric=decoded[0,:L]*ctx.sd+ctx.mu
        base_z=ctx.ae.encode(((ric-ctx.mu)/ctx.sd)[None])
    # Native capture must use the same checkpoint as the landscape.
    target,pred,ids,native_base=capture_native(ctx,b,61000+i)
    w=recover_from_ric(ric,22)
    bones=bone_lengths(w)
    ref_z=z
    sc=ctx.teacher.scales()
    rows=[]
    for alpha in GRID:
        for beta in GRID:
            wp,unreach=perturb(w,alpha,beta)
            rp=world_to_ric(wp,ric)
            normalized=(rp-ctx.mu)/ctx.sd
            zp=ctx.ae.encode(normalized[None])
            dp=ctx.ae.decode_for_valid_lengths(zp,l)[0,:L]
            wd=recover_from_ric(dp*ctx.sd+ctx.mu,22)
            terms=ctx.m.contact_sticking_residual(wp[None],g.reshape(1,2,6),st[None],
                lens,contact_calibration=sc,return_terms=True)
            enc_terms=ctx.m.contact_sticking_residual(wd[None],g.reshape(1,2,6),st[None],
                lens,contact_calibration=sc,return_terms=True)
            vs,speed,cl=split_velocity(wp,g,st,sc)
            physical_loss=sum(float(terms[k].mean()) for k in ('height_nll','pitch_nll','velocity_nll'))
            if not torch.allclose(sum(vs.values()),terms['velocity_nll'].sum(),rtol=2e-5,atol=.02):
                raise RuntimeError('velocity split mismatch')
            delta=(zp-base_z)[0,:,:T].T
            actual_native=float((pred+delta[ids]-target).square().mean())
            rv=torch.diff(wp[:,0],dim=0);rv[:,1]=0
            fv=torch.diff(wp[:,[7,8]],dim=0).norm(dim=-1)
            drift=[]
            for foot in range(2):
                mask=(cl[foot]==STICK).cpu().numpy();a=0
                while a<len(mask):
                    if not mask[a]:a+=1;continue
                    e=a+1
                    while e<len(mask) and mask[e]:e+=1
                    drift.append(float((wp[e,7+foot,[0,2]]-wp[a,7+foot,[0,2]]).norm()*100));a=e
            footv=torch.diff(wp[:,[7,8]],dim=0).norm(dim=-1)*20
            air=(st[:,1:]==0)&(st[:,:-1]==0)
            relv=torch.diff(wp[:,[7,8]]-wp[:,0,None,:],dim=0).norm(dim=-1)*20
            rows.append(dict(source=ctx.panel[i]['source'],variant=variant,alpha=alpha,beta=beta,
                latent_mse_to_recorded=float((zp-ref_z).square().mean()),
                latent_displacement_mse=float((zp-base_z).square().mean()),
                decoded_mse_to_recorded=float((dp-(raw[0,:L]-ctx.mu)/ctx.sd).square().mean()),
                direct_height=float(terms['height_nll'].mean()),direct_pitch=float(terms['pitch_nll'].mean()),
                velocity_stick=float(vs['stick']),velocity_slide=float(vs['slide']),velocity_free=float(vs['free']),
                direct_physical=physical_loss,encoded_physical=sum(float(enc_terms[k].mean()) for k in ('height_nll','pitch_nll','velocity_nll')),
                native_base=native_base,native_prediction_intervention=actual_native,
                combined_direct=actual_native+LAM*physical_loss,
                root_speed=float(rv.norm(dim=-1).mean()*20),
                foot_ankle_speed=float(fv.mean()*20),
                swing_speed=float(footv.T[air].mean()) if air.any() else None,
                relative_foot_speed=float(relv.mean()),
                body_speed=float(torch.diff(wp,dim=0).norm(dim=-1).mean()*20),
                sticking_cm_s=float(speed[cl==STICK].mean()*100) if (cl==STICK).any() else None,
                drift_cm=float(np.mean(drift)) if drift else None,
                bone_max_error_m=float((bone_lengths(wp)-bones).abs().max()),
                unreachable_fraction=float(unreach),invalid=bool(unreach>0 or (bone_lengths(wp)-bones).abs().max()>.005)))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
    p.add_argument('--variants',default='recorded');p.add_argument('--limit',type=int,default=48)
    p.add_argument('--refresh',action='store_true');a=p.parse_args();ctx=Context(a.device);dest=OUT/'results';dest.mkdir(exist_ok=True)
    for v in a.variants.split(','):
        if v!='recorded' and v not in VARIANTS:raise ValueError(v)
        if v!='recorded':ctx.load(v)
        for i in range(a.limit):
            f=dest/f'{v}_{i:03d}.json'
            if f.exists() and not a.refresh:continue
            rows=source(ctx,i,v)
            tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(rows,allow_nan=False)+'\n');tmp.replace(f)
            print(v,i,flush=True)

if __name__=='__main__':main()
