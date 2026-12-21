"""Native MSE derivatives under a world-to-encoder prediction intervention."""
import argparse,json,copy
from unittest.mock import patch
import torch
import models.MARDM as mm
from models.MARDM import MARDM
from utils.motion_process import recover_from_ric
from research.canonical_physics_continuation.train import physical
from .common import Context,OUT,VARIANTS
from .landscape import world_to_ric
from .directions import grads,projected,unit,world_metrics,motion_directions

def capture(ctx,b,ratio,t,i):
    z,l,txt,g,st,*_=b;diff=ctx.m.DiffMLPs.train_diffusion;old=diff.training_losses;cap=[]
    def loss(model,x_start,tt,model_kwargs=None,noise=None):
        def wrapper(x,t,**kw):
            pred=model(x,t,**kw);cap.append((x_start,pred));return pred
        return old(wrapper,x_start,torch.full_like(tt,t),model_kwargs,noise)
    def mask(lens,l,non_pad_mask=None):
        v=non_pad_mask;s=torch.rand(v.shape,device=v.device).masked_fill(~v,2)
        chosen=(s.argsort(1).argsort(1)<(lens.float()*ratio).ceil().long()[:,None])&v
        return v&~chosen,chosen
    torch.manual_seed(71000+i)
    with patch.object(mm,'sample_training_mask',side_effect=mask),patch.object(diff,'training_losses',side_effect=loss):
        val=MARDM.forward_loss(ctx.m,z,txt,l,geometry=g,contact_states=st,diffusion_objective='native')
    target,pred=cap[0];tokens=z[0,:,:int(l[0])].T
    ids=torch.cdist(target,tokens).argmin(-1)
    if (target-tokens[ids]).abs().max()>1e-5:raise RuntimeError('mapping')
    return target,pred,ids,float(val)

def run(ctx,i,variant,ratio):
    b=ctx.batch(i);z,l,txt,g,st,raw,lens=b;L=int(lens[0])
    with torch.no_grad():
        target,pred,ids,val=capture(ctx,b,ratio,25,i)
        torch.manual_seed(72000+i)
        dec,*_=physical(ctx.m,b,ctx.ae,ctx.mu,ctx.sd,ctx.teacher,
                          sequence_t=torch.tensor([25],device=ctx.d))
        template=(dec[0,:L]*ctx.sd+ctx.mu).double()
        base=recover_from_ric(template,22)
        bz=ctx.ae64.encoder(((template-ctx.mu.double())/ctx.sd.double())[None].permute(0,2,1))
    w=base.detach().requires_grad_(True)
    wm=world_metrics(w,g[0],st[0,:,:L],ctx.teacher.scales())
    dirs=motion_directions(w,wm)
    def objective(w):
        ric=world_to_ric(w,template)
        zz=ctx.ae64.encoder(((ric-ctx.mu.double())/ctx.sd.double())[None].permute(0,2,1))
        delta=(zz-bz)[0,:,:int(l[0])].T
        return (pred+delta[ids]-target).square().mean()
    loss=objective(w);grad=grads(loss,[w])[0];out={}
    for key,d in dirs.items():
        d=d.detach();h=1e-3
        with torch.no_grad():
            fds={str(h):float((objective(w+h*d)-objective(w-h*d))/(2*h)) for h in (1e-5,.0001,.001,.01)}
        out[key]=dict(analytic=float((grad*d).sum()),finite_difference=fds['0.0001'],finite_difference_by_h=fds)
    return dict(source=ctx.panel[i]['source'],variant=variant,mask=ratio,t=25,
                native_base=val,encoded_proxy_base=float(loss.detach()),directions=out)

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');p.add_argument('--refresh',action='store_true');a=p.parse_args()
    ctx=Context(a.device);ctx.m.requires_grad_(False);ctx.ae64=copy.deepcopy(ctx.ae).double()
    dest=OUT/'native_direction_results';dest.mkdir(exist_ok=True)
    for v in VARIANTS:
        ctx.load(v)
        for i in (0,8,20,36):
            for ratio in (.5,1.):
                f=dest/f'{v}_{i:03d}_{ratio}.json'
                if f.exists() and not a.refresh:continue
                row=run(ctx,i,v,ratio);tmp=f.with_suffix('.tmp')
                tmp.write_text(json.dumps(row,allow_nan=False)+'\n');tmp.replace(f)
                print(f.name,flush=True)
if __name__=='__main__':main()
