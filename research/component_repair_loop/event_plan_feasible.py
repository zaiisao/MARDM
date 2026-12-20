"""Native execution screen for the frozen event kernel on constructive foot plans."""
from common import *
from generator import setup
from event_plan import install
from physical import observations
from diagnostics.motion_metrics import metrics
from models.foot_contact.inference import recover_world_joints
from models.foot_contact.geometry import support_point_positions
from contextlib import nullcontext
import argparse
def plans(length,d):
 b=len(length);s={};h={}
 for mode in ('early','late','left','right'):
  st=torch.ones(b,2,196,device=d,dtype=torch.long);height=torch.zeros(b,2,196,device=d)
  for i,n in enumerate(length.tolist()):
   start=n//3 if mode!='late' else 2*n//3
   sides=[0] if mode=='left' else [1] if mode=='right' else [0,1]
   u=(torch.arange(7,device=d)+1)/8;arc=.5*9.81*(8/20)**2*u*(1-u)
   for side in sides:st[i,side,start:start+7]=0;height[i,side,start:start+7]=arc
   st[i,:,n:]=0
  s[mode]=st;h[mode]=height
 return s,h
@torch.inference_mode()
def main(split):
 torch.set_num_threads(2);d,model,post,ae=setup()
 w=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 rows=read(HERE/'manifests/splits.json')['splits'][split][:24]
 sc=read(baseline.STORE/'scales_64.json');records=[]
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  # Geometry is inferred from the reference motion only, as in the paired screen.
  g,_=post.geometry_encoder(a,t,l.repeat_interleave(2),side);gc=g.reshape(-1,2,6)
  states,target=plans(l,d);result={}
  for label in ('baseline','repair'):
   low={};ms={}
   for mode,st in states.items():
    torch.manual_seed(2026122800+start)
    with (install(model,st,w) if label=='repair' else nullcontext()):
     lat=model.generate(['A person is on a level floor.']*len(rr),l//4,18,1,geometry=g.reshape(-1,12),
      contact_states=st[:,:,:4*int((l//4).max())])
    yy=ae.decode_for_valid_lengths(lat,l//4);yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
    j=recover_world_joints(yy,l,m,sd);aa=j[:,:,[7,8]].permute(0,2,1,3);tt=j[:,:,[10,11]].permute(0,2,1,3)
    pts=support_point_positions(aa.reshape(-1,196,3),tt.reshape(-1,196,3),gc.reshape(-1,6)).reshape(-1,2,196,3,3)
    low[mode]=pts[...,1].min(-1).values.cpu()
    _,mv=observations(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu(),sc)
    extra=metrics(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu())
    ms[mode]=[dict(**v,penetration_max_m=e['penetration_max_m']) for v,e in zip(mv,extra)]
   vals=[]
   for i,n in enumerate(l.tolist()):
    def proj(a,b):
     dt=(target[a][i,:,:n]-target[b][i,:,:n]).cpu();pred=low[a][i,:,:n]-low[b][i,:,:n]
     return float((dt*pred).sum()/dt.square().sum().clamp_min(1e-8))
    v=dict(timing=proj('early','late'),laterality=proj('left','right'))
    for k in ('stick_cm_s','root_travel_m','swing_speed','penetration_max_m'):
     arr=[ms[q][i][k] for q in states];v[k]=float(np.mean(arr)) if all(a is not None for a in arr) else None
    vals.append(v)
   result[label]=vals
  records.extend(dict(id=r['source_id'],**{k:v[i] for k,v in result.items()}) for i,r in enumerate(rr))
  print(start+len(rr),'/',len(rows),flush=True)
 keys=list(records[0]['baseline'])
 out=dict(split=split,n=len(records),paired={k:ci([r['repair'][k]-r['baseline'][k] for r in records if r['repair'][k] is not None and r['baseline'][k] is not None]) for k in keys},
  margins={k:ci([r['repair'][k]-.9*r['baseline'][k] for r in records if r['repair'][k] is not None and r['baseline'][k] is not None]) for k in ('root_travel_m','swing_speed')},
  scope='Neutral caption and constructive planar foot plans. Projection of generated lowest support height difference onto ballistic target difference. Whole-body feasibility is unverified.')
 p=out['paired'];out['gate_pass']=bool(p['timing']['ci95'][0]>0 and p['laterality']['ci95'][0]>0 and p['stick_cm_s']['ci95'][1]<=5 and p['penetration_max_m']['ci95'][1]<=.01 and all(v['mean']>=0 for v in out['margins'].values()))
 dump(STORE/f'event_feasible_{split}_cases.json',records);dump(HERE/f'results/event_feasible_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','confirmation_C']);args=p.parse_args()
 main(args.split)
