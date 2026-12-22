"""Bounded reconstruction-only continuation of the velocity projection."""
import argparse,json
from pathlib import Path
import torch
from models.MARDM import MARDM
from research.upstream_aligned_continuation.run import Setup,schedule,atomic,write,CACHE
from research.complete_root_velocity_oracle.run import load_start
from research.complete_root_velocity_oracle.common import batch_train
from research.complete_root_velocity_oracle.conditioning import teacher_check,verify_generation

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
    p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    out=a.run;assert (out/'outcome.json').exists() and not (out/'velocity_01000.pt').exists()
    assert not json.loads((out/'conditioning_verification.json').read_text())['passed']
    d=torch.device(a.device);s=Setup(d,0.);s.mode();load_start(s)
    for p in s.params:p.requires_grad_(False)
    vp=s.m.DiffMLPs.net.enable_root_velocity().weight
    ck=torch.load(out/'velocity_00250.pt',map_location=d,weights_only=False)
    assert ck['step']==250
    with torch.no_grad():vp.copy_(ck['velocity_weight'])
    opt=torch.optim.AdamW([vp],lr=2e-4,betas=(.9,.99),weight_decay=0.)
    val=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    batches=schedule(s.tr,2,16)
    write(out/'adaptation_extension_config.json',dict(start=250,stop=1000,
        optimizer='fresh AdamW; previous run did not save optimizer moments',
        lr=2e-4,betas=[.9,.99],clip=1.,offset=2250,seed_base=53000))
    curve=json.loads((out/'conditioning_curve.json').read_text())
    for step in range(251,1001):
        torch.manual_seed(53000+step);torch.cuda.manual_seed_all(53000+step)
        z,l,txt,g,st,lens,v=batch_train(s,batches[2000+step-1],53000+step)
        opt.zero_grad(set_to_none=True)
        *_,loss=MARDM.forward_loss(s.m,z,txt,l,geometry=g,contact_states=st,
            root_velocity=v,return_prediction=True,return_vlb=True)
        if not torch.isfinite(loss):raise RuntimeError('nonfinite adaptation loss')
        loss.backward()
        gn=float(torch.nn.utils.clip_grad_norm_([vp],1.,error_if_nonfinite=True));opt.step()
        with (out/'adaptation_extension_log.jsonl').open('a') as f:
            f.write(json.dumps(dict(step=step,reconstruction=float(loss.detach()),gradient_norm=gn))+'\n')
        if step in (500,1000):
            curve[str(step)]=teacher_check(s,val)
            atomic(dict(step=step,velocity_weight=vp.detach().cpu()),out/f'velocity_{step:05d}.pt')
            write(out/'conditioning_curve_extended.json',curve)
            print('adaptation',step,flush=True)
    result=verify_generation(s,val)
    write(out/'conditioning_verification_01000.json',result)
    print('conditioning gate',result['passed'],flush=True)

if __name__=='__main__':main()
