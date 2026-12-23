"""Replay one saved objective and capture the cotangent entering Motion67's implicit inverse."""
import argparse, json
from pathlib import Path
import numpy as np, torch
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from run import (AE,NORM,DATA,POST,seed,dataset,batch_at,decode_intrinsic,
                 physical_nll_world)
from utils.motion_process import recover_from_ric
import chain

def main():
 p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:1');a=p.parse_args()
 dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2)
 snap=torch.load(a.snapshot,map_location='cpu',weights_only=False);step=int(snap['step'])
 mean_np=np.load(DATA/'Mean.npy').astype('float32');std_np=np.load(DATA/'Std.npy').astype('float32');mean=torch.tensor(mean_np,device=dev);std=torch.tensor(std_np,device=dev)
 ds=dataset('train',mean_np,std_np);batch=batch_at(ds,snap['indices'],100000+step,dev)
 assert batch[3]==snap['batch_sha256'],(batch[3],snap['batch_sha256'])
 norm=np.load(NORM);ae=AE_models['AE_Model'](input_width=67).to(dev).eval();ae.load_state_dict(torch.load(AE,map_location=dev,weights_only=False)['model']);ae.requires_grad_(False)
 post=ContactModel().to(dev).eval();post.load_state_dict(torch.load(POST,map_location=dev,weights_only=True)['state_dict']);post.requires_grad_(False)
 model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',temporal_stride=ae.temporal_stride,contact_model=post).to(dev).eval();ck=torch.load(a.checkpoint,map_location=dev,weights_only=False);model.load_state_dict(ck['mardm'],strict=False);model.clip_model.eval();model.requires_grad_(False)
 seed(200000+step);captions,motion,lens,_=batch;b,f=motion.shape[:2]
 with torch.no_grad():
  joints=recover_from_ric(motion*std+mean,22);sides=torch.arange(2,device=dev).repeat(b);text=model.encode_text(captions)
  geom,states=post.sample_posterior(joints[:,:,[7,8]].transpose(1,2).reshape(2*b,f,3),joints[:,:,[10,11]].transpose(1,2).reshape(2*b,f,3),lens.repeat_interleave(2),sides,text.repeat_interleave(2,0));geom=geom.reshape(b,12);states=states.reshape(b,2,f)
 pred=snap['prediction'].to(dev).requires_grad_(True);r,_,l,d=pred.shape
 decoded=decode_intrinsic(ae,pred.reshape(r*b,l,d).transpose(1,2),norm['mean'],norm['std'],lens)
 terms=physical_nll_world(decoded,lens.repeat(r),geom.repeat(r,1),states.repeat(r,1,1),post.observation_likelihood,
     torch.exp(torch.as_tensor(model.DiffMLPs.train_diffusion.posterior_log_variance_clipped,device=dev,dtype=torch.float32))[snap['timesteps'].to(dev).reshape(-1)],.0001)
 info={'step':step,'batch_sha256':batch[3],'captured':[]}
 original=chain._Point.backward
 def wrapped(ctx,g):
  aa=ctx.a;gg=g.detach().cpu().numpy();entry={'shape':list(gg.shape),'finite':bool(np.isfinite(gg).all()),'nan':int(np.isnan(gg).sum()),'inf':int(np.isinf(gg).sum()),'max_abs_finite':float(np.max(np.abs(gg[np.isfinite(gg)]))) if np.isfinite(gg).any() else None,'centre_finite':bool(np.isfinite(aa).all()),'centre_shape':list(aa.shape)}
  a.out.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.out.with_suffix('.npz'),centre=aa,cotangent=gg)
  info['captured'].append(entry);a.out.write_text(json.dumps(info,indent=2)+'\n')
  return original(ctx,g)
 chain._Point.backward=staticmethod(wrapped)
 try: sum(terms.values()).backward()
 except Exception as e: info['error']=type(e).__name__+': '+str(e)
 info['components']={k:float(v.detach()) for k,v in terms.items()};a.out.write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info,indent=2))
if __name__=='__main__':main()
