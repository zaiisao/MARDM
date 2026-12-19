"""Paired teacher-forced direct-xstart estimates and actual diffusion VLB terms."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from models.nelbo import continuous_token_vlb
from utils.train_utils import lengths_to_mask
from physical import observations

@torch.inference_mode()
def main():
 device=seed_device();z=dict(np.load(STORE/'plans_24.npz'));rows=panel(24)
 for which in ('P0','J3'):
  model,post,ae=models(device,which);diff=model.DiffMLPs.train_diffusion
  result=[]
  for start in range(0,len(rows),4):
   sl=slice(start,start+4);x=torch.tensor(z['x'][sl],device=device);l=torch.tensor(z['lengths'][sl],device=device)
   g=torch.tensor(z['geometry'][sl],device=device);b=len(l)
   target=ae.encode(x).permute(0,2,1).contiguous();nt=target.shape[1]
   valid=lengths_to_mask(l//4,nt);caps=[r['caption'] for r in rows[sl]]
   txt=model.encode_text(caps)
   seed(SEED+start);priority=torch.rand((b,nt),device=device).masked_fill(~valid,2)
   rank=priority.argsort(-1).argsort(-1)
   for fraction in (.5,1.):
    mask=(rank<((l//4)*fraction).round().clamp(min=1)[:,None])&valid
    inp=torch.where(mask[...,None],model.mask_latent.expand(b,nt,-1),target)
    conds={}
    for mode,key in [('correct','states'),('shifted','shifted'),('shuffled','shuffled'),('absent','states')]:
     st=torch.tensor(z[key][sl],device=device)
     hook=None
     if mode=='absent':
      hook=model.contact_adapter.register_forward_hook(lambda mod,inp,out:(out[0],torch.zeros_like(out[1]),out[2]))
     contact=model.contact_tokens(g.reshape(b,12),st,~valid)
     if hook:hook.remove()
     conds[mode]=model.forward(inp,txt,~valid,contact=contact)
    for ti in (0,10,25,40,49):
     seed(SEED+start*100+ti);noise=torch.randn_like(target)
     times=torch.full((int(mask.sum()),),ti,device=device,dtype=torch.long)
     tar=target[mask];noisy=diff.q_sample(tar,times,noise=noise[mask])
     for mode,hidden in conds.items():
      pred=model.DiffMLPs.net(noisy,times,c=hidden[mask])
      vlb=continuous_token_vlb(tar,noisy,pred,times,diff)
      err=(pred-tar).square().mean(-1)
      ids=mask.nonzero()[:,0]
      st0=torch.tensor(z['states'][sl],device=device)
      st1=torch.tensor(z[{'correct':'states','shifted':'shifted','shuffled':'shuffled','absent':'states'}[mode]][sl],device=device)
      changed=(st0!=st1).reshape(b,2,nt,4).any(1).any(-1)[mask]
      for i in range(b):
       sel=ids==i
       result.append(dict(source=start+i,model=which,t=ti,mask=fraction,condition=mode,
        mse=float(err[sel].mean()),endpoint_nll=float(vlb[sel].mean()) if ti==0 else None,
        reverse_kl=float(vlb[sel].mean()) if ti else None,
        changed_mse=float(err[sel&changed].mean()) if (sel&changed).any() else None,
        unchanged_mse=float(err[sel&~changed].mean()) if (sel&~changed).any() else None,
        tokens=int(sel.sum())))
      # Decode a full-mask clean estimate under the correct condition for independent physical metrics.
      if fraction==1 and mode=='correct':
       lat=target.clone();lat[mask]=pred
       y=ae.decode_for_valid_lengths(lat.permute(0,2,1),l//4)
       y=torch.nn.functional.pad(y,(0,0,0,196-y.shape[1])).cpu()
       from physical import save_observations
       sc=json.loads((STORE/'scales_24.json').read_text())
       path=STORE/f'teacher_{which}_t{ti}_{start:03d}.npz'
       mov=save_observations(path,y,l.cpu(),torch.tensor(z['mean']),torch.tensor(z['std']),g.cpu(),st0.cpu(),sc,np.arange(start,start+b))
       dump(path.with_suffix('.json'),mov)
   print('teacher',which,start+b,flush=True)
  dump(STORE/f'teacher_{which}.json',result)
 dump(STORE/'teacher_complete.json',dict(models=['P0','J3'],sources=24,
  estimator='direct xstart on matched q-noised targets, reference visible context; MSE per latent dimension, VLB continuous NLL/KL per token; uniform timestep expectation requires T weighting',
  caveat='Changed-region MSE measures transmission against original motion; edited plans may be incompatible.'))
if __name__=='__main__':main()
