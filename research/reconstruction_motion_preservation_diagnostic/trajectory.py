"""Actual checkpoint displacements versus local proxy movement derivatives."""
import json
import torch
from .common import Context,OUT,VARIANTS,LAM
from .directions import grads,dot, norm,world_metrics
from research.canonical_physics_continuation.train import physical
from utils.motion_process import recover_from_ric

def main():
    ctx=Context('cuda:0')
    checkpoints={}
    for v in ('00000_raw','00100_raw','00250_raw'):
        ck=ctx.load(v)
        checkpoints[v]=[x.clone() for x in ck['raw']]
    dest=OUT/'results/trajectory.json';rows=[]
    for start,end in (('00000_raw','00100_raw'),('00100_raw','00250_raw')):
        ctx.load(start)
        delta=[(b-a).to(ctx.d) for a,b in zip(checkpoints[start],checkpoints[end])]
        for i in (0,8,20,36):
            b=ctx.batch(i);z,l,txt,g,st,raw,lens=b;L=int(lens[0])
            for t in (5,25,45):
                def probe():
                    torch.manual_seed(72000+i)
                    pred,pl,_,_=physical(ctx.m,b,ctx.ae,ctx.mu,ctx.sd,ctx.teacher,
                                         sequence_t=torch.tensor([t],device=ctx.d))
                    w=recover_from_ric(pred*ctx.sd+ctx.mu,22)[0,:L]
                    return pl,world_metrics(w,g[0],st[0,:,:L],ctx.teacher.scales())
                pl,metrics=probe()
                pg=grads(pl,ctx.params)
                mg={k:grads(v,ctx.params) for k,v in metrics.items()}
                linear={k:dot(v,delta) for k,v in mg.items()}
                base={k:float(v.detach()) for k,v in metrics.items()}
                # Disposable 1% of observed interval; restore exactly afterward.
                saved=[p.detach().clone() for p in ctx.params]
                try:
                    with torch.no_grad():
                        for p,x,d in zip(ctx.params,saved,delta):p.copy_(x+.01*d)
                        _,pert=probe()
                    finite={k:(float(pert[k])-base[k])/.01 for k in base}
                finally:
                    with torch.no_grad():
                        for p,x in zip(ctx.params,saved):p.copy_(x)
                rows.append(dict(start=start,end=end,source=ctx.panel[i]['source'],t=t,
                    displacement_norm=norm(delta),physical_gradient_dot_displacement=dot(pg,delta),
                    metric_linear=linear,metric_finite_difference=finite))
    dest.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
