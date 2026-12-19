"""Frozen motion-text similarity and generated-state re-inference, separately from fixed-plan metrics."""
import sys,glob,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from diagnostics.motion_metrics import metrics
from physical import observations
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
 em=torch.tensor(json.loads((HERE/'manifests/eval_mean.json').read_text()),device=device,dtype=torch.float32)
 es=torch.tensor(json.loads((HERE/'manifests/eval_std.json').read_text()),device=device,dtype=torch.float32)
 for folder in sorted(STORE.glob('gen_*')):
  if not (folder/'complete.json').exists() or (folder/'offline_version2.json').exists() or folder.name.endswith('_trace'):continue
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
   sc=json.loads((STORE/f'scales_{n}.json').read_text())
   _,inferred=observations(x.cpu(),l.cpu(),m.cpu(),sd.cpu(),g.cpu(),path,sc)
   for k,idx in enumerate(ix):
    valid=int(l[k]);reassign=float((path[k,:,:valid]!=s[k,:,:valid].cpu()).float().mean())
    res.append(dict(source=int(idx),text_cosine=float(sim[k]),**mm[k],
      inferred_path=path_stats(path[k].numpy(),int(l[k])),
      state_reassignment_fraction=reassign,reinferred_stick_cm_s=inferred[k]['stick_cm_s'],
      reinferred_episode_cm=inferred[k]['episode_cm']))
  dump(folder/'offline_version2.json',res);print(folder.name,flush=True)
 dump(STORE/'semantics_complete.json',dict(note='MotionCLIP cosine and P3 re-inferred paths, separate from fixed plan metrics.'))
if __name__=='__main__':main()
