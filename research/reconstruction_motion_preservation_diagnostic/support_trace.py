"""Trace velocity likelihood through support, root and relative velocities."""
import json,math,torch
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,classify_contact_transitions,STICK,SLIDE
from utils.motion_process import recover_from_ric
from research.canonical_physics_continuation.train import physical
from .common import Context,OUT,VARIANTS

@torch.no_grad()
def extract(ctx,i,t):
    b=ctx.batch(i);z,l,txt,g,st,raw,lens=b;L=int(lens[0])
    torch.manual_seed(72000+i)
    dec,*_=physical(ctx.m,b,ctx.ae,ctx.mu,ctx.sd,ctx.teacher,sequence_t=torch.tensor([t],device=ctx.d))
    w=recover_from_ric(dec*ctx.sd+ctx.mu,22)[0,:L]
    pts=support_point_positions(w[:,[7,8]].transpose(0,1),w[:,[10,11]].transpose(0,1),g[0].reshape(2,6))
    ix=support_indices(st[0,:,:L][:,1:])[...,None,None].expand(-1,-1,1,3)
    vel=(pts[:,1:].gather(2,ix)-pts[:,:-1].gather(2,ix)).squeeze(2)[...,[0,2]]*20
    root=(torch.diff(w[:,0],dim=0)[:,[0,2]]*20)[None].expand_as(vel)
    classes=classify_contact_transitions(st[0,:,:L][:,:-1],st[0,:,:L][:,1:])
    return vel,root,classes

def run(ctx,i,t):
    vel,root,classes=extract(ctx,i,t)
    # Independent velocity coordinates expose the cancellation path.
    root=root.detach().requires_grad_()
    relative=(vel-root.detach()).detach().requires_grad_()
    support=root+relative
    sc=ctx.teacher.scales();out={}
    for key,mask,sd in (('stick',classes==STICK,sc['stick_speed_sd']),
        ('slide',classes==SLIDE,sc['slide_speed_sd']),
        ('free',(classes!=STICK)&(classes!=SLIDE),sc['free_speed_sd'])):
        loss=(.5*(support/sd).square()+torch.as_tensor(sd,device=ctx.d).log()+.5*math.log(2*math.pi)).sum(-1)[mask].sum()
        gs,gr,gf=torch.autograd.grad(loss,(support,root,relative),retain_graph=True)
        out[key]=dict(n=int(mask.sum()),nll=float(loss.detach()),
            support_gradient_norm=float(gs.norm()),root_gradient_norm=float(gr.norm()),
            relative_gradient_norm=float(gf.norm()),
            root_reduction_derivative=-float((gr*root).sum().detach()),
            relative_reduction_derivative=-float((gf*relative).sum().detach()))
    return out

def main():
    ctx=Context('cuda:0');ctx.m.requires_grad_(False)
    dest=OUT/'support_trace_results';dest.mkdir(exist_ok=True)
    for v in VARIANTS:
        ctx.load(v)
        for i in (0,8,20,36):
            for t in (5,25,45):
                f=dest/f'{v}_{i:03d}_{t}.json'
                if f.exists():continue
                f.write_text(json.dumps(dict(variant=v,source=ctx.panel[i]['source'],t=t,
                    terms=run(ctx,i,t)),indent=2)+'\n')
if __name__=='__main__':main()
