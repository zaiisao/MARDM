"""Synthetic identifiability controls and fixed-geometry text-prior interventions."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from cv_stats import sample_chain,path_stats
from components import text_encoder,encode
from models.foot_contact.geometry import load_support_geometry,support_point_positions,foot_frame,flat_ankle_to_toe_angle
from models.foot_contact.chain import chain_marginals
from models.foot_contact.semantics import classify_contact_transitions,STICK,SLIDE

@torch.inference_mode()
def main():
 device=seed_device();seed(SEED);post=models(device,generator=False);cl=text_encoder(device)
 geo=torch.tensor(load_support_geometry()['left']['mean'],device=device).float().reshape(1,6)
 T=80;time=torch.arange(T,device=device)/20
 cases=[]
 for name in ('planted','sliding','airborne','roll','alternating','grounded_slip'):
  ankle=torch.zeros(1,T,3,device=device)
  if name in ('sliding','grounded_slip'):ankle[0,:,0]=.3*time
  flat=float(flat_ankle_to_toe_angle(geo)[0]);pitch=torch.full((T,),flat,device=device)
  if name=='roll':pitch=flat-.45*torch.sin(time*math.pi/2).square()
  toe=ankle+torch.stack((.2*torch.cos(pitch),.2*torch.sin(pitch),torch.zeros_like(pitch)),-1)[None]
  pad=support_point_positions(ankle,toe,geo)[:,:,1,1]
  h=pad.clone()
  lift=torch.zeros(T,device=device)
  if name=='airborne':lift[:]=.18
  if name=='alternating':lift=.16*(torch.sin(time*math.pi*2)>0).float()
  if name=='roll':
   tip=support_point_positions(ankle,toe,geo)[:,:,2,1]
   h=torch.where((pitch<flat-.2)[None],tip,h)
  offset=-h+lift[None]
  ankle[:,:,1]+=offset;toe[:,:,1]+=offset
  truth=torch.ones(1,T,dtype=torch.long,device=device)
  if name in ('sliding','grounded_slip'):truth[:]=2
  if name=='airborne':truth[:]=0
  if name=='roll':truth[0]=torch.where(pitch<flat-.2,5,1)
  if name=='alternating':truth[0]=torch.where(lift>0,0,1)
  frame,edge=post.compatibility(ankle,toe,geo,torch.tensor([T],device=device))
  text=encode(cl,['A person stands still.'],device)
  init,prior=post.contact_prior(text,geo,torch.tensor([0],device=device),T)
  full,_=chain_marginals(init,frame,prior+edge,torch.tensor([T],device=device))
  emission=frame.softmax(-1)
  temporal,_=chain_marginals(init,frame,prior,torch.tensor([T],device=device))
  edgeonly,_=chain_marginals(torch.zeros_like(init),frame,edge,torch.tensor([T],device=device))
  # Solve for known offsets using all three observed support positions.
  pts=support_point_positions(ankle,toe,geo)
  d,u,L,_=foot_frame(ankle,toe)
  design=torch.stack((d[0,0]*L[0,0],u[0,0]*L[0,0]),dim=-1)
  recovered=torch.linalg.lstsq(design,(pts[0,0]-ankle[0,0]).T).solution.T.reshape(-1)
  qm,qc=post.geometry_encoder(ankle,toe,torch.tensor([T],device=device),torch.tensor([0],device=device))
  cases.append(dict(case=name,full_accuracy=float((full.argmax(-1)==truth).float().mean()),
   frame_accuracy=float((emission.argmax(-1)==truth).float().mean()),
   prior_frame_accuracy=float((temporal.argmax(-1)==truth).float().mean()),
   edge_frame_accuracy=float((edgeonly.argmax(-1)==truth).float().mean()),
   full_truth_mass=float(full.gather(-1,truth[...,None]).mean()),
   q_geometry_error=float((qm-geo).norm()),known_support_recovery_error=float((recovered-geo[0]).norm()),
   support_design_rank=int(torch.linalg.matrix_rank(design))))
 prompts=['A person stands still.','A person walks forward.','A person runs forward.',
  'A person stands on their left leg.','A person stands on their right leg.',
  'A person jumps once and lands.','A person jumps repeatedly.','A person walks and then stops.',
  'A person slides across the floor.','A person climbs stairs.']
 text=encode(cl,prompts,device)
 # Use the same anatomical geometry on both feet to isolate text and side.
 g=geo.expand(2*len(prompts),-1).contiguous()
 txt=text.repeat_interleave(2,0);side=torch.arange(2,device=device).repeat(len(prompts))
 init,edge=post.contact_prior(txt,g,side,100)
 gen=torch.Generator().manual_seed(SEED)
 paths=sample_chain(init.cpu(),torch.zeros(len(g),100,7),edge.cpu(),torch.full((len(g),),100),16,gen)
 prior=[]
 for i,p in enumerate(prompts):
  stats=[path_stats(paths[d,2*i:2*i+2].numpy(),100) for d in range(16)]
  prior.append(dict(prompt=p,draws=stats))
 dump(STORE/'fixtures_refined.json',dict(synthetic=cases,prior=prior,
   caveat='Synthetic intended states are fixture labels. Geometry recovery from observed support points is identifiable by construction. Posterior encoder has no such observations.'))
 print('fixtures complete',flush=True)
if __name__=='__main__':main()
