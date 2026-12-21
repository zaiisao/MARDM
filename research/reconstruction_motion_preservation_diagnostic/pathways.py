"""Matched teacher, full-mask and archived native-generation comparisons."""
import argparse,gzip,json
from unittest.mock import patch
import numpy as np
import torch
import models.MARDM as mm
from models.MARDM import MARDM
from utils.motion_process import recover_from_ric
from .common import Context,OUT,VARIANTS,ROOT
from .directions import native_control
from .landscape import split_velocity
from research.canonical_physics_continuation.train import physical
from verification.direct_consolidation.archived_metrics import metrics

def measure(ctx,decoded,b):
    z,l,txt,g,st,raw,lens=b
    L=int(lens[0]);world=recover_from_ric(decoded[0,:L]*ctx.sd+ctx.mu,22)
    sc={k:float(v) for k,v in ctx.teacher.scales().items()}
    row=metrics(world,g[0],st[0,:,:L],sc)
    terms=ctx.m.contact_sticking_residual(world[None],g.reshape(1,2,6),st[:,:,:L],lens,
        contact_calibration=ctx.teacher.scales(),return_terms=True)
    row.update({k:float(terms[k+'_nll'].mean()) for k in ('height','pitch','velocity')})
    row['body_speed_m_s']=float(torch.diff(world,dim=0).norm(dim=-1).mean()*20)
    return row

@torch.no_grad()
def native_prediction(ctx,b,t,ratio,seed):
    z,l,txt,g,st,*_=b;diff=ctx.m.DiffMLPs.train_diffusion
    old=diff.training_losses;captures=[]
    def loss(model,x_start,tt,model_kwargs=None,noise=None):
        def wrapper(x,t,**kw):
            pred=model(x,t,**kw);captures.append((x_start,pred));return pred
        return old(wrapper,x_start,torch.full_like(tt,t),model_kwargs,noise)
    def mask(lens,l,non_pad_mask=None):
        v=non_pad_mask;s=torch.rand(v.shape,device=v.device).masked_fill(~v,2)
        chosen=(s.argsort(1).argsort(1)<(lens.float()*ratio).ceil().long()[:,None])&v
        return v&~chosen,chosen
    torch.manual_seed(seed)
    with patch.object(mm,'sample_training_mask',side_effect=mask),patch.object(diff,'training_losses',side_effect=loss):
        val=MARDM.forward_loss(ctx.m,z,txt,l,geometry=g,contact_states=st,diffusion_objective='native')
    target,pred=captures[0];tokens=z[0,:,:int(l[0])].T
    ids=torch.cdist(target,tokens).argmin(-1)
    if (target-tokens[ids]).abs().max()>1e-5:raise RuntimeError('token mapping failed')
    out=tokens.clone()
    for j in range(len(ids)-1,-1,-1):out[ids[j]]=pred[j]
    return ctx.ae.decode_for_valid_lengths(out.T[None],l),float(val)

@torch.no_grad()
def run(ctx,i,variant):
    b=ctx.batch(i);z,l,txt,g,st,raw,lens=b
    rows=[]
    for t in (5,25,45):
        for ratio in (.5,1.):
            dec,loss=native_prediction(ctx,b,t,ratio,81000+i)
            rows.append(dict(path='native_teacher_masked',t=t,mask=ratio,native_mse=loss,**measure(ctx,dec,b)))
        torch.manual_seed(82000+i)
        noise=torch.randn_like(z)
        tt=torch.full((1,),t,device=ctx.d,dtype=torch.long)
        ix,x,token_t,c=ctx.m.full_mask_probe(z.permute(0,2,1),txt,l,tt,g,st,noise=noise.permute(0,2,1))
        direct=ctx.m.direct_contact(st,torch.arange(z.shape[-1],device=ctx.d)[None]>=l[:,None])
        pred=ctx.m.DiffMLPs.net(x,token_t,c,s=direct.reshape(-1,56)[ix])
        dense=z.permute(0,2,1).reshape(-1,z.shape[1]).index_copy(0,ix,pred).reshape(1,-1,z.shape[1]).permute(0,2,1)
        dec=ctx.ae.decode_for_valid_lengths(dense,l)
        rows.append(dict(path='full_mask_xstart',t=t,mask=1.,latent_mse=float((dense-z).square().mean()),**measure(ctx,dec,b)))
        dec,*_=physical(ctx.m,b,ctx.ae,ctx.mu,ctx.sd,ctx.teacher,sequence_t=tt,noise=noise)
        rows.append(dict(path='physical_ddim_proxy',t=t,mask=1.,**measure(ctx,dec,b)))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0')
    p.add_argument('--variants',default=','.join(VARIANTS));p.add_argument('--limit',type=int,default=48)
    a=p.parse_args();ctx=Context(a.device);dest=OUT/'pathway_results';dest.mkdir(exist_ok=True)
    for v in a.variants.split(','):
        ctx.load(v)
        for i in range(a.limit):
            f=dest/f'{v}_{i:03d}.json'
            if f.exists():continue
            rows=run(ctx,i,v);tmp=f.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(source=ctx.panel[i]['source'],variant=v,rows=rows),allow_nan=False)+'\n')
            tmp.replace(f);print(f.name,flush=True)
if __name__=='__main__':main()
