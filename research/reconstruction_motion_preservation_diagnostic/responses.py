"""Matched contact-plan responses at t=25, compared with archived native rollouts."""
import argparse,json
import torch
from .common import Context,OUT,VARIANTS
from .pathways import native_prediction
from research.canonical_physics_continuation.train import physical
from utils.motion_process import recover_from_ric
from verification.direct_consolidation.archived_metrics import plans,direction,slide_direction

@torch.no_grad()
def run(ctx,i):
    b=ctx.batch(i);z,l,txt,g,st,raw,lens=b;L=int(lens[0])
    variants=plans(st,lens);out={}
    for mode in ('native_mask_half','native_mask_full','full_mask_xstart','physical_proxy'):
        worlds={}
        for name,plan in variants.items():
            bb=(z,l,txt,g,plan,raw,lens)
            if mode.startswith('native'):
                dec,_=native_prediction(ctx,bb,25,.5 if mode=='native_mask_half' else 1.,81000+i)
            else:
                torch.manual_seed(82000+i);noise=torch.randn_like(z)
                tt=torch.full((1,),25,device=ctx.d,dtype=torch.long)
                if mode=='full_mask_xstart':
                    ix,x,tt,c=ctx.m.full_mask_probe(z.permute(0,2,1),txt,l,tt,g,plan,noise=noise.permute(0,2,1))
                    direct=ctx.m.direct_contact(plan,torch.arange(z.shape[-1],device=ctx.d)[None]>=l[:,None])
                    pred=ctx.m.DiffMLPs.net(x,tt,c,s=direct.reshape(-1,56)[ix])
                    dense=z.permute(0,2,1).reshape(-1,z.shape[1]).index_copy(0,ix,pred).reshape(1,-1,z.shape[1]).permute(0,2,1)
                    dec=ctx.ae.decode_for_valid_lengths(dense,l)
                else:dec,*_=physical(ctx.m,bb,ctx.ae,ctx.mu,ctx.sd,ctx.teacher,sequence_t=tt,noise=noise)
            worlds[name]=recover_from_ric(dec[0,:L]*ctx.sd+ctx.mu,22)
        scores={}
        for name in ('shifted','side_swapped','slide_swapped'):
            fn=slide_direction if name=='slide_swapped' else direction
            scores[name]=fn(worlds['correct'],worlds[name],g[0],st[0,:,:L],variants[name][0,:,:L])
        out[mode]=scores
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');a=p.parse_args()
    ctx=Context(a.device);dest=OUT/'response_results';dest.mkdir(exist_ok=True)
    for v in VARIANTS:
        ctx.load(v)
        for i in range(48):
            f=dest/f'{v}_{i:03d}.json'
            if f.exists():continue
            r=run(ctx,i);tmp=f.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(source=ctx.panel[i]['source'],variant=v,responses=r),allow_nan=False)+'\n')
            tmp.replace(f);print(f.name,flush=True)
if __name__=='__main__':main()
