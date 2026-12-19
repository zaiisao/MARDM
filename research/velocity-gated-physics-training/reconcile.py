import argparse,json
from pathlib import Path
from unittest.mock import patch
import torch
from eval_common import *
from models.contact_conditioning import load_contact_conditioning_checkpoint

@torch.no_grad()
def main():
 device=torch.device('cuda:0');torch.cuda.set_device(device)
 torch.cuda.set_per_process_memory_fraction(.38,device);torch.set_num_threads(4)
 model,post,ae,mean,std,names=init(device,False)
 original={n:p.detach().clone() for n,p in model.named_parameters() if n in names}
 rows,x,lens=panel_data(device,mean,std);caps=[r['caption'] for r in rows]
 z=ae.encode(x); ps=plans(model,post,x,lens,mean,std,caps,SEED)
 result=[]
 checkpoints=[('corrected_P0',None),('original_P0','/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt'),
 ('J3','/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/J3/checkpoint_001000.pt'),
 ('native_MSE_B','/disk3/jaehoon/loss_isolation_20261219/arm_B/step_1000.pt')]
 for label,path in checkpoints:
  for n,p in model.named_parameters():
   if n in original:p.copy_(original[n])
  if path:
   try:
    cp=torch.load(path,map_location='cpu',weights_only=False)
    if 'ema_no_clip' in cp:
     inc=model.load_state_dict(cp['ema_no_clip'],strict=False)
     if inc.unexpected_keys:raise ValueError(inc.unexpected_keys)
    else:load_contact_conditioning_checkpoint(model,cp,'ema')
   except (OSError,KeyError,ValueError,RuntimeError) as e:
    result.append(dict(checkpoint=label,unavailable=str(e)));continue
  for condition in ('correct','shifted','shuffled','state_absent','absent'):
   g,s=ps[condition]
   hook=None
   if condition=='state_absent':
    def clear(module,inputs,out):return out[0],torch.zeros_like(out[1]),out[2]
    hook=model.contact_adapter.register_forward_hook(clear)
   try:
    for t in (25,49):
     seed(SEED+t);noise=torch.randn_like(z.permute(0,2,1))
     st=torch.full_like(lens,t)
     ix,noisy,tt,cond=model.full_mask_probe(z.permute(0,2,1),caps,lens//4,st,g,s,noise)
     pred=model.DiffMLPs.ddim_x0(noisy,tt,cond)
     err=(pred-z.permute(0,2,1).reshape(-1,z.shape[1])[ix]).square().mean(-1)
     for i,r in enumerate(rows):
      result.append(dict(checkpoint=label,condition=condition,t=t,motion_id=r['motion_id'],
       mse=float(err[(ix//z.shape[-1])==i].mean())))
    # One source per stratum for bounded native generation.
    take=torch.tensor([0,3,6,9,12,15],device=device)
    ll=lens[take];gg=None if g is None else g[take];ss=None if s is None else s[take]
    seed(SEED+99)
    out=model.generate([caps[i] for i in take.tolist()],ll//4,18,1,geometry=gg,contact_states=ss,
       initial_priorities=torch.rand(len(ll),int(ll.max())//4,device=device))
    decoded=ae.decode_for_valid_lengths(out,ll//4)
    for k,i in enumerate(take.tolist()):
     m=measure(decoded[k],ps['correct'][0][i],ps['correct'][1][i],lens[i],mean,std)
     result.append(dict(checkpoint=label,condition=condition,generated=True,motion_id=rows[i]['motion_id'],metrics=m))
   finally:
    if hook:hook.remove()
 Path(OUT,'reconciliation.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
