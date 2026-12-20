"""Factor geometry and prior-sampled contact plans in matched native generation."""
from common import *
from cv_stats import sample_chain
from physical import observations
from diagnostics.motion_metrics import metrics
from utils.evaluators import MotionCLIP
import argparse

@torch.inference_mode()
def main():
 d=device();model,post,ae=baseline.models(d,'P0')
 rows=read(HERE/'manifests/splits.json')['splits']['development'][:24]
 sc=read(baseline.STORE/'scales_64.json')
 folder=STORE/'geometry_plan_mediation_dev';folder.mkdir(exist_ok=True)
 records=[]
 for start in range(0,len(rows),4):
  dest=folder/f'{start:04d}.json'
  if dest.exists():records.extend(read(dest));continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  caps=[r['caption'] for r in rr];text=model.encode_text(caps).repeat_interleave(2,0);fl=l.repeat_interleave(2)
  enc=post.geometry_encoder
  pm,pc=post.geometry_population(text,side)
  rng=torch.Generator(device=d).manual_seed(202612205500+start)
  eps=torch.randn(pm.shape,device=d,generator=rng)
  ga=enc.anatomical_mean[side]+(enc.anatomical_chol[side]@eps[...,None]).squeeze(-1)
  gb=pm+(pc@eps[...,None]).squeeze(-1)
  plans={}
  for name,g in [('A',ga),('B',gb)]:
   ini,edge=post.contact_prior(text,g,side,196)
   plans[name]=sample_chain(ini.cpu(),torch.zeros(len(side),196,7),edge.cpu(),fl.cpu(),1,
    torch.Generator().manual_seed(202612205501+start))[0].reshape(len(rr),2,196).to(d)
  batch=[dict(id=r['source_id'],arms={}) for r in rr]
  for gn,g in [('A',ga),('B',gb)]:
   for sn,st in plans.items():
    torch.manual_seed(202612205502+start)
    lat=model.generate(caps,l//4,18,1,geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())])
    yy=ae.decode_for_valid_lengths(lat,l//4)
    yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1])).cpu()
    for label,plan in [('fixed_A',plans['A']),('supplied',st)]:
     _,mv=observations(yy,l.cpu(),m.cpu(),sd.cpu(),ga.reshape(-1,2,6).cpu(),plan.cpu(),sc)
     ex=metrics(yy,l.cpu(),m.cpu(),sd.cpu(),ga.reshape(-1,2,6).cpu(),plan.cpu())
     for i,(v,e) in enumerate(zip(mv,ex)):
      batch[i]['arms'].setdefault(gn+sn,{})[label]=dict(**v,event_f1_100ms=e['event_f1_100ms'],event_error_s=e['event_error_s'])
  for i,v in enumerate(batch):
   n=int(l[i]);v['plan_disagreement']=float((plans['A'][i,:,:n]!=plans['B'][i,:,:n]).float().mean())
  dump(dest,batch);records.extend(batch);print(start+len(rr),'/',len(rows),flush=True)
 keys=('stick_cm_s','episode_cm','contact_height','penetration','root_travel_m','swing_speed','body_speed','cancellation','event_f1_100ms','event_error_s')
 out=dict(n=len(records),plan_disagreement=ci([r['plan_disagreement'] for r in records]),contrasts={})
 for label in ('fixed_A','supplied'):
  out['contrasts'][label]={}
  for name,a,b in [('direct_at_A','BA','AA'),('plan_at_A','AB','AA'),('direct_at_B','BB','AB'),('total','BB','AA')]:
   out['contrasts'][label][name]={k:ci([r['arms'][a][label][k]-r['arms'][b][label][k] for r in records
    if r['arms'][a][label][k] is not None and r['arms'][b][label][k] is not None]) for k in keys}
 out['scope']='Exploratory 24-source factorial. A is fixed SMPL geometry, B learned text prior. Geometry and sampled contact path are crossed with common noise. All metrics use fixed A geometry. fixed_A scores use A plan for all arms; supplied scores change labels. Plan effects include changes in the supplied plan, not a uniquely additive causal decomposition.'
 dump(HERE/'results/geometry_plan_mediation.json',out)
 print(json.dumps(out['plan_disagreement']),flush=True)
if __name__=='__main__':main()
