"""Factorized temporal contact inference on known, matched synthetic motions."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from cv_stats import ci
from diagnostics.components import text_encoder,encode
from models.foot_contact.geometry import load_support_geometry,flat_ankle_to_toe_angle,support_point_positions
from models.foot_contact.chain import chain_marginals

@torch.inference_mode()
def main():
 device=seed_device();post=models(device,generator=False);cl=text_encoder(device)
 geo=load_support_geometry();g=torch.tensor([geo[s]['mean'] for s in ('left','right')],device=device).float()
 T=100;time=torch.arange(T,device=device)/20;side=torch.arange(2,device=device)
 lengths=torch.full((2,),T,device=device);flat=flat_ankle_to_toe_angle(g)
 rows=[]
 for speed in (0.,.05,.15,.30,.60):
  for pattern in ('flat','alternating_air'):
   ankle=torch.zeros(2,T,3,device=device);ankle[...,0]=speed*time
   pitch=flat[:,None].expand(2,T)
   toe=ankle+torch.stack((pitch.cos(),pitch.sin(),torch.zeros_like(pitch)),-1)*.2
   pad=support_point_positions(ankle,toe,g)[:,:,1,1]
   lift=torch.zeros(2,T,device=device)
   if pattern=='alternating_air':
    lift=.16*((torch.sin(time[None]*2*math.pi+side[:,None]*math.pi))>0).float()
   offset=lift-pad;ankle[...,1]+=offset;toe[...,1]+=offset
   truth=torch.where(lift>0,0,1 if speed==0 else 2).long()
   fr,ed=post.compatibility(ankle,toe,g,lengths)
   uniform=torch.full((2,7),-math.log(7),device=device)
   uniform_edge=torch.full((2,T-1,7,7),-math.log(7),device=device)
   prompts=['A person stands still.' if speed==0 else 'A person slides across the floor.']*2
   wrong=['A person slides across the floor.' if speed==0 else 'A person stands still.']*2
   for label,caption in [('correct',prompts),('distractor',wrong),('uniform',None),('frame_only',None),
                          ('prior_frame',prompts),('edge_only',None)]:
    if caption is not None:
     ini,edge=post.contact_prior(encode(cl,caption,device),g,side,T)
    else:ini,edge=uniform,uniform_edge
    if label=='frame_only':p=fr.softmax(-1)
    else:
     total=edge if label=='prior_frame' else edge+ed
     if label=='edge_only':total=ed
     p,_=chain_marginals(ini,fr,total,lengths)
    truep=p.gather(-1,truth[...,None]).squeeze(-1)
    rows.append(dict(speed=speed,pattern=pattern,method=label,accuracy=float((p.argmax(-1)==truth).float().mean()),
     true_probability=float(truep.mean()),nll=float(-truep.clamp_min(1e-12).log().mean()),
     slide_mass=float(p[...,2].mean()),stick_mass=float(p[...,1].mean())))
 dump(STORE/'contact_identifiability_cases.json',rows)
 dump(HERE/'results'/'contact_identifiability.json',dict(cases=rows,
  scope='Known synthetic flat support and slip speed, two feet. Uniform chain removes learned prior; frame-only removes edge factors. Speed >0 labels denote intentional sliding by construction. Alternating airborne trajectories have abrupt boundaries and are geometric fixtures.'))
 print('contact identifiability complete',flush=True)
if __name__=='__main__':
 main()
 dump(STORE/'contact_identifiability_complete.json',dict(stage='contact_identifiability'))
