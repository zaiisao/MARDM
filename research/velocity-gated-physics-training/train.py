"""Matched native-MSE continuations with frozen P3 and a small train-only calibration."""
import argparse,json,math,shutil
from pathlib import Path
import torch
from vg_common import *

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--arm',choices=['calibrate','A','B','C','D'],required=True)
 p.add_argument('--device',default='cuda:0');p.add_argument('--output',default=OUT)
 a=p.parse_args();device=torch.device(a.device)
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.cuda.set_device(device);torch.set_num_threads(4)
 torch.cuda.set_per_process_memory_fraction(.38,device)
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 model,post,ae,mean,std,names=init(device)
 params=[p for p in model.parameters() if p.requires_grad]
 dl=loader();it=iter(dl)
 def batch(step):
  nonlocal it
  seed(SEED+10*step)
  try:b=next(it)
  except StopIteration:it=iter(dl);b=next(it)
  return prepare(b,model,post,ae,mean,std,device,SEED+10*step+1)
 if a.arm=='calibrate':
  rows=[]
  for step in range(4):
   c,m,l,z,g,s=batch(step);seed(SEED+10*step+2)
   A=native(model,z,c,l,g,s)
   ag=norm(grad(A,params))
   seed(SEED+10*step+3)
   pred,full,_,t=proxy(model,post,ae,mean,std,z,c,l,g,s)
   fg=norm(grad(full,params))
   model.velocity_supervision='stick'
   gated,_=model.physics_nll(pred,frame_lengths=l//4*4,mean=mean,std=std,sequence_t=t,
       geometry=g,contact_states=s,contact_calibration=post.scales())
   cg=norm(grad(gated,params));model.velocity_supervision='all'
   rows.append(dict(batch=step,A=float(A.detach()),full=float(full.detach()),gated=float(gated.detach()),
                    A_norm=ag,full_norm=fg,gated_norm=cg))
  import numpy as np
  ratios=[max(r['full_norm'],r['gated_norm'])/r['A_norm'] for r in rows]
  coef=min(.075/np.median(ratios),.20/max(ratios))
  alpha=min(1.,math.sqrt(sum(r['gated_norm']**2 for r in rows)/sum(r['full_norm']**2 for r in rows)))
  result=dict(seed=SEED,batches=rows,coefficient=float(coef),attenuation=float(alpha),
              rule='min(.075/median, .20/max) of max(full,gated)/A norms; alpha pooled RMS gated/full capped at 1')
  (out/'calibration.json').write_text(json.dumps(result,indent=2)+'\n');return
 cal=json.loads((out/'calibration.json').read_text());coef=cal['coefficient'];alpha=cal['attenuation']
 weight=0. if a.arm=='A' else coef*(alpha if a.arm=='D' else 1.)
 model.velocity_supervision='stick' if a.arm=='C' else 'all'
 opt=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.99),weight_decay=1e-5)
 ema={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
 dest=out/a.arm;dest.mkdir(exist_ok=False)
 cfg=dict(arm=a.arm,seed=SEED,updates=1000,batch_size=4,workers=0,objective='native_MSE'+
          ('' if a.arm=='A' else ' + weighted physical NLL'),velocity_supervision=model.velocity_supervision,
          physical_coefficient=weight,common_coefficient=coef,attenuation=alpha,
          posterior='frozen corrected P3',representation='native RIC',trainable_names=list(names),
          optimizer='fresh AdamW lr=1e-4 betas=(.9,.99) wd=1e-5 warmup=75',ema=.99,
          paths=dict(base=BASE,p0=P0,p3=P3,p3_config=P3CFG,ae=AE),
          sha256={k:sha(v) for k,v in dict(base=BASE,p0=P0,p3=P3,p3_config=P3CFG,ae=AE).items()},
          device=torch.cuda.get_device_name(device),calibration_sha256=sha(out/'calibration.json'))
 (dest/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
 def save(step):
  raw={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad}
  torch.save(dict(step=step,raw=raw,ema={n:v.cpu() for n,v in ema.items()},
                  optimizer=opt.state_dict(),metadata=cfg),dest/f'step_{step:04d}.pt')
 save(0)
 with (dest/'training.jsonl').open('w',buffering=1) as f:
  for step in range(1000):
   c,m,l,z,g,s=batch(step);digest=stream_hash(c,m,l,g,s)
   seed(SEED+10*step+2);A=native(model,z,c,l,g,s)
   B=A.new_zeros(());parts={}
   if a.arm!='A':
    seed(SEED+10*step+3)
    _,B,met,_=proxy(model,post,ae,mean,std,z,c,l,g,s)
    parts={k:float(met['contact_'+k+'_nll_graph'].detach()) for k in ('height','pitch','velocity')}
   loss=A+weight*B
   opt.zero_grad(set_to_none=True);loss.backward()
   if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
    raise FloatingPointError(f'nonfinite step {step}')
   gn=norm([p.grad for p in params])
   before=[p.detach().clone() for p in params]
   for group in opt.param_groups:group['lr']=1e-4*min(1.,(step+1)/75.)
   opt.step()
   with torch.no_grad():
    update=norm([p.detach()-v for p,v in zip(params,before)])
    for n,p in model.named_parameters():
     if n in ema:ema[n].lerp_(p.detach(),.01)
   del before
   row=dict(step=step+1,A=float(A.detach()),B=float(B.detach()),total=float(loss.detach()),
            components=parts,gradient_norm=gn,optimizer_update_l2=update,stream_sha256=digest,
            occupancy=(torch.bincount(s.reshape(-1),minlength=7).float()/s.numel()).cpu().tolist())
   f.write(json.dumps(row)+'\n')
   if (step+1)%100==0:print(a.arm,step+1,flush=True)
   if step+1 in (100,300,500,1000):save(step+1)
 (dest/'completion.json').write_text(json.dumps({'successful_updates':1000})+'\n')
if __name__=='__main__':main()
