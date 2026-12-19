"""Action, timing, laterality and geometry controls for the frozen contact prior."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from cv_stats import sample_chain,path_stats,ci
from diagnostics.components import text_encoder,encode
from models.foot_contact.geometry import load_support_geometry

def summary(paths):
 # [draw,2,T]; report event structure per draw, not independent frames.
 out=[]
 for s in paths.numpy():
  ground=s!=0;air=(~ground).all(0)
  events=np.flatnonzero(np.diff(np.r_[False,air,False].astype(int))==1)
  switches=np.diff(s,axis=-1)!=0
  out.append(dict(left_contact=float(ground[0].mean()),right_contact=float(ground[1].mean()),
   left_slide=float(np.isin(s[0],[2,4,6]).mean()),right_slide=float(np.isin(s[1],[2,4,6]).mean()),
   both_air=float(air.mean()),both_ground=float(ground.all(0).mean()),
   bilateral_alternation=float((ground[0]^ground[1]).mean()),
   air_episodes=int(len(events)),first_air_frame=int(events[0]) if len(events) else None,
   switches_first=float(switches[:,:switches.shape[1]//2].mean()*20),
   switches_last=float(switches[:,switches.shape[1]//2:].mean()*20)))
 return out
@torch.inference_mode()
def main():
 device=seed_device();post=models(device,generator=False);cl=text_encoder(device)
 prompts=['A person stands still.','A person walks forward.','A person runs forward.',
 'A person stands on their left leg.','A person stands on their right leg.',
 'A person jumps once and lands.','A person jumps repeatedly.',
 'A person walks and then stops.','A person slides across the floor.','A person climbs stairs.']
 T=196;draws=32;txt=encode(cl,prompts,device).repeat_interleave(2,0)
 side=torch.arange(2,device=device).repeat(len(prompts));an=load_support_geometry()
 means=torch.tensor([an[s]['mean'] for s in ('left','right')],device=device).float()
 cov=torch.tensor([an[s]['covariance'] for s in ('left','right')],device=device).float()
 eigval,eigvec=torch.linalg.eigh(cov);delta=eigvec[:,:,-1]*eigval[:,-1:].sqrt()
 base=means[side];results={};saved={}
 for label,g in [('base',base),('minus_1sd',base-delta[side]),('plus_1sd',base+delta[side])]:
  init,edge=post.contact_prior(txt,g,side,T)
  gen=torch.Generator().manual_seed(SEED+909)
  paths=sample_chain(init.cpu(),torch.zeros(len(g),T,7),edge.cpu(),torch.full((len(g),),T),draws,gen)
  saved[label]=paths.numpy()
  for i,p in enumerate(prompts):
   ss=paths[:,2*i:2*i+2];r=summary(ss)
   results[f'{label}|{p}']={k:ci([x[k] for x in r]) for k in r[0]}
   durations=[]
   for path in ss.numpy():
    for foot in path:
     cuts=np.r_[0,np.flatnonzero(np.diff(foot)!=0)+1,len(foot)]
     durations.extend((int(foot[a]),int(b-a)) for a,b in zip(cuts[:-1],cuts[1:]))
   results[f'{label}|{p}']['episode_duration_frames']={
    str(state):{'n':len(ds),'quantiles':np.quantile(ds,[.1,.5,.9]).tolist()}
    for state in range(7) if (ds:=[n for st,n in durations if st==state])}
   if label=='base':
    # Permute right-foot time within each draw, preserving its occupancy.
    rng=np.random.default_rng(SEED)
    null=[float(((s[0]!=0)^(s[1,rng.permutation(T)]!=0)).mean()) for s in ss.numpy()]
    results[f'{label}|{p}']['independent_time_shuffle_alternation']=ci(null)
 np.savez_compressed(STORE/'prior_coherence_paths.npz',**saved)
 dump(HERE/'results'/'prior_coherence.json',dict(prompts=prompts,frames=T,draws=draws,results=results,
  scope='Prior samples at fixed anatomical means and ± one anatomical principal-component SD. Intervals describe sampling variability across paths, not source-motion uncertainty. No independent action labels.'))
 print('prior coherence complete',flush=True)
if __name__=='__main__':
 main()
 dump(STORE/'prior_coherence_complete.json',dict(stage='prior_coherence'))
