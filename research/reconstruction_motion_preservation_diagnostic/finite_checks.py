"""Double-precision finite differences for the physical world-space likelihood."""
import json
import torch
from .common import Context,OUT,VARIANTS
from .directions import grads,motion_directions,world_terms,world_metrics
from research.canonical_physics_continuation.train import physical
from utils.motion_process import recover_from_ric

def main():
    ctx=Context('cuda:0');ctx.m.requires_grad_(False)
    dest=OUT/'finite_check_results';dest.mkdir(exist_ok=True)
    for v in VARIANTS:
        ctx.load(v)
        for i in (0,8,20,36):
            b=ctx.batch(i);z,l,txt,g,st,raw,lens=b;L=int(lens[0])
            for t in (5,25,45):
                f=dest/f'{v}_{i:03d}_{t}.json'
                with torch.no_grad():
                    torch.manual_seed(72000+i)
                    dec,*_=physical(ctx.m,b,ctx.ae,ctx.mu,ctx.sd,ctx.teacher,sequence_t=torch.tensor([t],device=ctx.d))
                    w=recover_from_ric(dec*ctx.sd+ctx.mu,22)[0,:L].double()
                w.requires_grad_();gg=g[0].double();ss=st[0,:,:L]
                terms=world_terms(ctx,w,gg,ss,lens)
                dirs=motion_directions(w,world_metrics(w,gg,ss,ctx.teacher.scales()))
                row={}
                for name,d in dirs.items():
                    row[name]={}
                    for key,loss in terms.items():
                        grad=grads(loss,[w])[0]
                        analytic=float((grad*d).sum()) if grad is not None else 0.
                        with torch.no_grad():
                            fd={str(h):float((world_terms(ctx,w+h*d,gg,ss,lens)[key]-
                               world_terms(ctx,w-h*d,gg,ss,lens)[key])/(2*h)) for h in (1e-4,1e-5,1e-6)}
                        row[name][key]=dict(analytic=analytic,finite_difference=fd)
                f.write_text(json.dumps(dict(variant=v,source=ctx.panel[i]['source'],t=t,checks=row),indent=2)+'\n')
if __name__=='__main__':main()
