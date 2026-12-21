"""Disposable local latent directions with movement-neutral first-order constraints."""
import argparse,json
import torch
from .common import Context,OUT
from .landscape import capture_native,world_to_ric
from .directions import grads,projected,unit,world_metrics
from utils.motion_process import recover_from_ric

def run(ctx,i,rms_values=(.01,.05)):
    b=ctx.batch(i);z,l,txt,g,st,raw,lens=b;L=int(lens[0])
    target,pred,ids,_=capture_native(ctx,b,61000+i)
    z=z.detach().requires_grad_(True)
    decoded=ctx.ae.decode_for_valid_lengths(z,l)
    w=recover_from_ric(decoded*ctx.sd+ctx.mu,22)[0,:L]
    nll,terms=ctx.m.physics_nll(decoded,frame_lengths=lens,mean=ctx.mu,std=ctx.sd,
        sequence_t=torch.zeros(1,device=ctx.d,dtype=torch.long),geometry=g,contact_states=st,
        contact_calibration=ctx.teacher.scales())
    met=world_metrics(w,g[0],st[0,:,:L],ctx.teacher.scales())
    gp=grads(nll,[z])[0];gr=grads(met['root'],[z])[0];gf=grads(met['relative'],[z])[0]
    gs=grads(met['stick'],[z])[0]
    dirs={'physical':-unit(gp),'movement_neutral_physical':-unit(projected(gp,[gr,gf])),
          'root_reduction':-unit(gr),'stick_neutral_root_reduction':-unit(projected(gr,[gs]))}
    base=z.detach();base_metrics={k:float(v.detach()) for k,v in met.items()}
    rows=[]
    for name,d in dirs.items():
        for rms in rms_values:
            with torch.no_grad():
                zz=base+d*(rms*base.numel()**.5)
                dec=ctx.ae.decode_for_valid_lengths(zz,l)
                ww=recover_from_ric(dec*ctx.sd+ctx.mu,22)[0,:L]
                nn,_=ctx.m.physics_nll(dec,frame_lengths=lens,mean=ctx.mu,std=ctx.sd,
                    sequence_t=torch.zeros(1,device=ctx.d,dtype=torch.long),geometry=g,
                    contact_states=st,contact_calibration=ctx.teacher.scales())
                mm=world_metrics(ww,g[0],st[0,:,:L],ctx.teacher.scales())
                delta=(zz-base)[0,:,:int(l[0])].T
                loss=(pred+delta[ids]-target).square().mean()
                rows.append(dict(direction=name,latent_rms=rms,physical=float(nn),
                    native_prediction_intervention=float(loss),metrics={k:float(v) for k,v in mm.items()}))
    return dict(source=ctx.panel[i]['source'],base_physical=float(nll.detach()),base_metrics=base_metrics,
        base_native=float((pred-target).square().mean()),rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');a=p.parse_args()
    ctx=Context(a.device);ctx.m.requires_grad_(False)
    dest=OUT/'latent_direction_results';dest.mkdir(exist_ok=True)
    for i in range(48):
        f=dest/f'{i:03d}.json'
        if f.exists():continue
        result=run(ctx,i);tmp=f.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,allow_nan=False)+'\n');tmp.replace(f)
        print(i,flush=True)
if __name__=='__main__':main()
