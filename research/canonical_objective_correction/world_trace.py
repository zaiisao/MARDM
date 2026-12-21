"""Corrected physical directional derivatives in world and support coordinates."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
from models.canonical_objective import shared_prediction,generation_regularizers
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,classify_contact_transitions,STICK
from utils.motion_process import recover_from_ric
from research.reconstruction_motion_preservation_diagnostic.common import Context,VARIANTS
from research.reconstruction_motion_preservation_diagnostic.directions import motion_directions,world_metrics
OUT=Path(__file__).resolve().parent

def main():
    ctx=Context('cuda:2');rows=[]
    for variant in VARIANTS:
        ctx.load(variant)
        for i in (0,8,20,36):
            z,l,txt,g,st,raw,lens=ctx.batch(i);L=int(lens[0])
            for t in (5,25,45):
                torch.manual_seed(91000+i)
                with torch.no_grad():
                    p,*_=shared_prediction(ctx.m,z,txt,l,g,st,sequence_t=torch.tensor([t],device=ctx.d),
                        mask=torch.ones((1,int(l[0])),device=ctx.d,dtype=torch.bool))
                    dec=ctx.ae.decode_for_valid_lengths(p,l)
                    w=recover_from_ric(dec*ctx.sd+ctx.mu,22)[0,:L].detach()
                w.requires_grad_();s=st[0,:,:L]
                with patch('models.canonical_objective.recover_from_ric',return_value=w[None]):
                    terms=generation_regularizers(dec,lengths=lens,mean=ctx.mu,std=ctx.sd,
                        geometry=g,states=st,scales=ctx.teacher.scales())
                metrics=world_metrics(w,g[0],s,ctx.teacher.scales())
                dirs=motion_directions(w,metrics)
                result={}
                for key,loss in terms.items():
                    grad=torch.autograd.grad(loss,w,retain_graph=True,allow_unused=True)[0]
                    result[key]={name:float((grad*d).sum()) if grad is not None else 0.
                                 for name,d in dirs.items()}
                pts=support_point_positions(w[:,[7,8]].transpose(0,1),w[:,[10,11]].transpose(0,1),g.reshape(2,6))
                ix=support_indices(s[:,1:])[...,None,None].expand(-1,-1,1,3)
                v=(pts[:,1:].gather(2,ix)-pts[:,:-1].gather(2,ix)).squeeze(2)[...,[0,2]]*20
                root=(torch.diff(w[:,0],dim=0)[:,[0,2]]*20)[None].expand_as(v).detach().requires_grad_()
                relative=(v.detach()-root.detach()).requires_grad_()
                stick=classify_contact_transitions(s[:,:-1],s[:,1:])==STICK
                sd=ctx.teacher.scales()['stick_speed_sd']
                loss=(((root+relative)/sd).square().sum(-1)*stick).sum()/max(2*(L-1),1)
                gr,gf=torch.autograd.grad(loss,(root,relative))
                rows.append(dict(variant=variant,source=ctx.panel[i]['source'],t=t,
                    world_directional_derivatives=result,
                    stick_root_velocity_reduction=-float((gr*root).sum().detach()),
                    stick_relative_velocity_reduction=-float((gf*relative).sum().detach())))
    (OUT/'results/world_trace.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
