"""Matched shared and historical objectives on displacement grids; read-only."""
import argparse,json
import torch
from models.canonical_objective import shared_objective,generation_regularizers
from research.reconstruction_motion_preservation_diagnostic.common import Context,VARIANTS,LAM
from research.reconstruction_motion_preservation_diagnostic.landscape import (
    GRID,perturb,world_to_ric,bone_lengths,capture_native)
from research.canonical_physics_continuation.train import physical
from utils.motion_process import recover_from_ric
from models.foot_contact.semantics import classify_contact_transitions, STICK
from research.reconstruction_motion_preservation_diagnostic.landscape import split_velocity
import numpy as np
from pathlib import Path

OUT=Path(__file__).resolve().parent

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=48)
    args=p.parse_args()
    ctx=Context(args.device);coef=json.loads((OUT/'calibration.json').read_text())['coefficient']
    dest=OUT/'results'/'landscapes';dest.mkdir(parents=True,exist_ok=True)
    for variant in ('recorded',)+VARIANTS:
        for i in range(args.start,args.end):
            path=dest/f'{variant}_{i:03d}.json'
            if path.exists():continue
            if variant!='recorded':ctx.load(variant)
            z,l,txt,g,st,raw,lens=ctx.batch(i)
            L=int(lens[0]);t=torch.tensor([25],device=ctx.d)
            mask=torch.ones((1,int(l[0])),device=ctx.d,dtype=torch.bool)
            torch.manual_seed(61000+i)
            total,terms=shared_objective(ctx.m,z,txt,l,g,st,
                decoder=lambda x:ctx.ae.decode_for_valid_lengths(x,l),
                mean=ctx.mu,std=ctx.sd,scales=ctx.teacher.scales(),coefficient=coef,
                sequence_t=t,mask=mask)
            shared=terms['predicted']
            torch.manual_seed(62000+i)
            old_dec,*_=physical(ctx.m,(z,l,txt,g,st,raw,lens),ctx.ae,ctx.mu,ctx.sd,ctx.teacher,sequence_t=t)
            target,npred,ids,_=capture_native(ctx,(z,l,txt,g,st,raw,lens),61000+i)
            anchor=raw[:,:L] if variant=='recorded' else (terms['decoded'][:,:L]*ctx.sd+ctx.mu)
            old_z=ctx.ae.encode(old_dec)
            anchor_z=ctx.ae.encode(((anchor-ctx.mu)/ctx.sd))
            w=recover_from_ric(anchor[0],22);bones=bone_lengths(w)
            rows=[]
            for alpha in GRID:
                for beta in GRID:
                    wp,unreach=perturb(w,alpha,beta)
                    ric=world_to_ric(wp,anchor[0])
                    zp=ctx.ae.encode(((ric-ctx.mu)/ctx.sd)[None])
                    delta=zp-anchor_z
                    pred=shared+delta
                    dec=ctx.ae.decode_for_valid_lengths(pred,l)
                    reg=generation_regularizers(dec,lengths=lens,mean=ctx.mu,std=ctx.sd,
                                                geometry=g,states=st,scales=ctx.teacher.scales())
                    recon=float((pred-z).square().mean())
                    old_recon=float((npred+delta[0].T[ids]-target).square().mean())
                    # Historical physical prediction remains independent, with the same
                    # encoded intervention applied to its separately sampled estimate.
                    old_shift=old_dec + (ctx.ae.decode_for_valid_lengths(old_z+delta,l)
                                         -ctx.ae.decode_for_valid_lengths(old_z,l))
                    _,old_terms=ctx.m.physics_nll(old_shift,frame_lengths=lens,mean=ctx.mu,
                        std=ctx.sd,sequence_t=t,geometry=g,contact_states=st,
                        contact_calibration=ctx.teacher.scales())
                    old_phys=sum(float(old_terms[f'contact_{k}_nll_graph']) for k in ('height','pitch','velocity'))
                    values={k:float(v) for k,v in reg.items()}
                    vel=torch.diff(wp[:,0],dim=0)[:,[0,2]].norm(dim=-1)*20
                    _,speed,cl=split_velocity(wp,g,st[0,:,:L],ctx.teacher.scales())
                    air=(st[0,:,1:L]==0)&(st[0,:,:L-1]==0)
                    fv=torch.diff(wp[:,[7,8]],dim=0).norm(dim=-1).T*20
                    drift=[]
                    for foot in range(2):
                        active=(cl[foot]==STICK).cpu().numpy();a=0
                        while a<len(active):
                            if not active[a]:a+=1;continue
                            e=a+1
                            while e<len(active) and active[e]:e+=1
                            drift.append(float((wp[e,7+foot,[0,2]]-wp[a,7+foot,[0,2]]).norm()*100));a=e
                    rows.append(dict(alpha=alpha,beta=beta,reconstruction=recon,
                        **values,physical=sum(values.values()),combined=recon+coef*sum(values.values()),
                        historical_reconstruction=old_recon,historical_physical=old_phys,
                        historical_combined=old_recon+LAM*old_phys,
                        root_speed=float(vel.mean()),
                        swing_speed=float(fv[air].mean()) if air.any() else None,
                        body_speed=float(torch.diff(wp,dim=0).norm(dim=-1).mean()*20),
                        sticking_cm_s=float(speed[cl==STICK].mean()*100) if (cl==STICK).any() else None,
                        drift_cm=float(np.mean(drift)) if drift else None,
                        decoded_mse_to_recorded=float((dec-(raw[:,:L]-ctx.mu)/ctx.sd).square().mean()),
                        bone_max_error=float((bone_lengths(wp)-bones).abs().max()),
                        unreachable=float(unreach)))
            path.write_text(json.dumps(rows,allow_nan=False)+'\n')
        print(variant,'done',flush=True)
if __name__=='__main__':main()
