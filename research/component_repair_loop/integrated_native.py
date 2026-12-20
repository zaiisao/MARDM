"""Evaluate coexistence of the event adapter and committed physical output stream."""
from common import *
from generator import setup
from event_plan import install as event_install
from physical_output_stream import install as stream_install
from pose_output_stream import install as pose_install
from event_plan_feasible import plans
from physical_native import bone_error
from physical import observations
from diagnostics.motion_metrics import metrics
from models.foot_contact.inference import recover_world_joints
from models.foot_contact.geometry import support_point_positions
from contextlib import nullcontext
import argparse

@torch.inference_mode()
def main(split,candidate):
 torch.set_num_threads(2);d,model,post,ae=setup()
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 pw=torch.load(STORE/{'original':'native_commit_calibrated.pt','eventfit':'event_physical_calibrated.pt','meanfit':'event_physical_mean_calibrated.pt','posefit':'pose_physical_calibrated.pt'}[candidate],map_location=d,weights_only=True)
 rows=(read(HERE/'manifests/physical_confirmation_E.json')['rows'] if split=='confirmation_E'
       else read(HERE/'manifests/splits.json')['splits']['development'][:24])
 sc=read(baseline.STORE/'scales_64.json')
 stats=torch.load(STORE/'pose_physical_stats.pt',map_location=d,weights_only=True) if candidate=='posefit' else None
 tag=candidate+'_' if candidate!='original' else ''
 folder=STORE/f'integrated_native_{tag}{split}';folder.mkdir(exist_ok=True)
 records=[]
 for start in range(0,len(rows),4):
  path=folder/f'{start:04d}.json'
  if path.exists():records.extend(read(path));continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  g,_=post.geometry_encoder(a,t,l.repeat_interleave(2),side);gc=g.reshape(-1,2,6)
  states,target=plans(l,d);res={}
  for label in ('event','combined'):
   low={};ms={};ys={}
   for mode,st in states.items():
    torch.manual_seed(2026122800+start)
    with event_install(model,st,ew):
     ctx=(pose_install(model,st,g,ae,m,sd,pw,stats) if candidate=='posefit' else stream_install(model,st,g,ae,m,sd,pw)) if label=='combined' else nullcontext()
     with ctx as finish:
      lat=model.generate(['A person is on a level floor.']*len(rr),l//4,18,1,
       geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())])
      if label=='combined':lat=finish(lat)
    yy=ae.decode_for_valid_lengths(lat,l//4)
    yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]));ys[mode]=yy
    j=recover_world_joints(yy,l,m,sd)
    aa=j[:,:,[7,8]].permute(0,2,1,3);tt=j[:,:,[10,11]].permute(0,2,1,3)
    pts=support_point_positions(aa.reshape(-1,196,3),tt.reshape(-1,196,3),gc.reshape(-1,6)).reshape(-1,2,196,3,3)
    low[mode]=pts[...,1].min(-1).values.cpu()
    _,mv=observations(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu(),sc)
    ex=metrics(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu())
    ms[mode]=[dict(**v,penetration_max_m=e['penetration_max_m']) for v,e in zip(mv,ex)]
   vals=[]
   for i,n in enumerate(l.tolist()):
    def proj(a,b):
     dt=(target[a][i,:,:n]-target[b][i,:,:n]).cpu()
     pred=low[a][i,:,:n]-low[b][i,:,:n]
     return float((dt*pred).sum()/dt.square().sum().clamp_min(1e-8))
    v=dict(timing=proj('early','late'),laterality=proj('left','right'))
    for k in ('stick_cm_s','episode_cm','root_travel_m','swing_speed','penetration_max_m'):
     arr=[ms[q][i][k] for q in states];v[k]=float(np.mean(arr)) if all(a is not None for a in arr) else None
    vals.append(v)
   res[label]=vals
   if label=='event':event_ys=ys
   else:
    bones=[bone_error(ys[q],event_ys[q],l,m,sd) for q in states]
    for i,v in enumerate(vals):v['bone_rms_m']=float(np.mean([b[i] for b in bones]))
  batch=[dict(id=r['source_id'],**{k:v[i] for k,v in res.items()}) for i,r in enumerate(rr)]
  dump(path,batch);records.extend(batch);print(split,start+len(rr),'/',len(rows),flush=True)
 keys=[k for k in records[0]['event']]
 paired={k:ci([r['combined'][k]-r['event'][k] for r in records if r['combined'].get(k) is not None and r['event'].get(k) is not None]) for k in keys}
 bone=ci([r['combined']['bone_rms_m'] for r in records])
 red=ci([1-r['combined']['stick_cm_s']/r['event']['stick_cm_s'] for r in records if r['event']['stick_cm_s'] and r['combined']['stick_cm_s'] is not None])
 margins={k:ci([r['combined'][k]-.9*r['event'][k] for r in records if r['combined'][k] is not None and r['event'][k] is not None]) for k in ('root_travel_m','swing_speed')}
 out=dict(n=len(records),paired=paired,bone_rms_m=bone,stick_reduction=red,movement_margin=margins,
  scope='Constructive foot plans, neutral caption, event-only versus combined. Whole-body feasibility unverified.')
 out['gate_pass']=bool(paired['timing']['ci95'][0]>=-.02 and paired['laterality']['ci95'][0]>=-.02 and
  red['mean']>=.1 and red['ci95'][0]>0 and paired['episode_cm']['ci95'][1]<=0 and
  paired['penetration_max_m']['ci95'][1]<=.01 and bone['ci95'][1]<=.005 and all(v['mean']>=0 for v in margins.values()))
 dump(HERE/f'results/integrated_native_{tag}{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','confirmation_E']);p.add_argument('--candidate',choices=['original','eventfit','meanfit','posefit'],default='original');a=p.parse_args();main(a.split,a.candidate)
