"""Frozen motion-text similarity and generated-state re-inference, separately from fixed-plan metrics."""
import sys,glob,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from diagnostics.motion_metrics import metrics
from cv_stats import sample_chain,path_stats
from utils.evaluators import MotionCLIP
from models.foot_contact.chain import chain_marginals
from diagnostics.components import text_encoder,encode

@torch.inference_mode()
def main():
 device=seed_device();torch.set_num_threads(2)
 ck='/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar'
 model=MotionCLIP(67)
 model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['contrast_model'])
 model.to(device).eval().requires_grad_(False)
 post=models(device,generator=False)
 em=torch.tensor(np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_mean.npy'),device=device)
 es=torch.tensor(np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_std.npy'),device=device)
 for folder in sorted(STORE.glob('gen_*')):
  if not (folder/'complete.json').exists() or (folder/'offline.json').exists() or folder.name.endswith('_trace'):continue
  n=int(folder.name.split('_')[1]);rows=panel(n);z=dict(np.load(STORE/f'plans_{n}.npz'));res=[]
  gen=torch.Generator().manual_seed(SEED)
  for file in sorted(folder.glob('batch_*.npz')):
   a=dict(np.load(file));ix=a['indices'];l=torch.tensor(z['lengths'][ix],device=device)
   x=torch.tensor(a['motion'],device=device);g=torch.tensor(a['geometry'],device=device);s=torch.tensor(a['states'],device=device)
   m=torch.tensor(z['mean'],device=device);sd=torch.tensor(z['std'],device=device)
   y=(x*sd+m-em)/es
   caps=[rows[i]['caption'] for i in ix]
   sim=torch.nn.functional.cosine_similarity(model.encode_motion(y,l),model.encode_text(caps))
   mm=metrics(x.cpu(),l.cpu(),m.cpu(),sd.cpu(),g.cpu(),s.cpu())
   j,ank,toe,side=feet(x,l,m,sd);fl=l.repeat_interleave(2);gg=g.reshape(-1,6)
   txt=post.text_encoder if hasattr(post,'text_encoder') else None
   frame,edge=post.compatibility(ank,toe,gg,fl)
   # Motion-conditioned posterior with the same caption and supplied geometry.
   # Reuse the generator's text representation from P3's training CLIP convention.
   if not hasattr(main,'clipmodel'):main.clipmodel=text_encoder(device)
   te=encode(main.clipmodel,caps,device).repeat_interleave(2,0)
   init,trans=post.contact_prior(te,gg,side,x.shape[1])
   path=sample_chain(init.cpu(),frame.cpu(),(trans+edge).cpu(),fl.cpu(),1,gen)[0].reshape(len(ix),2,-1)
   for k,idx in enumerate(ix):
    res.append(dict(source=int(idx),text_cosine=float(sim[k]),**mm[k],
      inferred_path=path_stats(path[k].numpy(),int(l[k]))))
  dump(folder/'offline.json',res);print(folder.name,flush=True)
if __name__=='__main__':main()
