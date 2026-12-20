"""Localize caption versus plan-distribution shift in the structured readout."""
from common import *
from generator import setup
from event_plan import install as event_install,features as event_features
from temporal_plan import ordered
from native_event_physical_features import features as physical_features
from native_absolute_event_fit import height_features
from native_oracle_distill_expanded import predict
from native_oracle_horizontal_contract import decode,root_contract,observe_y
from native_joint_event_ladder import observe
from bone_contract import project
from event_plan_feasible import plans
from cv_stats import sample_chain
from physical_direct import NON
from physical_native import bone_error
from diagnostics.motion_metrics import event_error

@torch.inference_mode()
def main():
 torch.set_num_threads(2);d,model,post,ae=setup()
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 dw=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 fw=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 fit=torch.load(STORE/'native_structured_expanded_fit.pt',map_location=d,weights_only=True)
 rows=read(HERE/'manifests/splits.json')['splits']['development'][:12];records=[]
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  g,_=post.geometry_encoder(a,t,fl,side);gc=g.reshape(-1,2,6)
  frame,vel=post.compatibility(a,t,g,fl);txt=model.encode_text(caps).repeat_interleave(2,0)
  ini,edge=post.contact_prior(txt,g,side,196)
  postpath=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,
   torch.Generator().manual_seed(2026124400+start))[0].reshape(len(rr),2,196).to(d)
  synthetic,_=plans(l,d);conditions={'constructive':synthetic['early'],'posterior':postpath}
  per=[dict(id=r['source_id'],conditions={}) for r in rr]
  for plan,st in conditions.items():
   for caption,cc in [('generic',['A person is on a level floor.']*len(rr)),('actual',caps)]:
    torch.manual_seed(2026124401+start)
    with event_install(model,st,ew):
     lat=model.generate(cc,l//4,18,1,geometry=g.reshape(-1,12),
      contact_states=st[:,:,:4*int((l//4).max())]).transpose(1,2)
    nt=lat.shape[1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
    ef=event_features(ordered(st[:,:,:4*nt],nt))
    full=torch.nn.functional.pad(lat+((ef@(dw+nw))*valid[...,None]),(0,0,0,49-nt))
    pf=physical_features(ae,full,l,st,gc,m,sd)
    full=full+((pf@fw)*(torch.arange(49,device=d)[None]<l[:,None]//4)[...,None])
    low,j0,b0,s0,t0,sw0,p0=observe(ae,full,l,st,gc,m,sd)
    hf=height_features(low[:,None],st[:,None],l)[:,0]
    ep=torch.nn.functional.pad(ef,(0,0,0,49-nt))
    delta=predict(torch.cat((hf,ep,full),-1),fit)*(torch.arange(49,device=d)[None]<l[:,None]//4)[...,None]
    y0=decode(ae,full,l);y=project(root_contract(decode(ae,full+delta,l),y0),y0,m,sd)
    lo,j,b,s,tr,sw,pen=observe_y(y,l,st,gc,m,sd)
    bone_base=bone_error(y0,y0,l,m,sd);bone_candidate=bone_error(y,y0,l,m,sd)
    for i,n in enumerate(l.tolist()):
      def rms(v):return float(v[i,:n].square().mean().sqrt())
      ev=event_error((st[i,:,:n]!=0).cpu().numpy(),(lo[i,:,:n].abs()<=.04).cpu().numpy())
      per[i]['conditions'][plan+'_'+caption]=dict(speed_ratio=float(s[i]/s0[i]) if s0[i]>1e-6 else None,
       event_f1=ev[1],event_error=ev[0],root=rms(j[:,:,0:1]-j0[:,:,0:1]),
       non=rms(j[:,:,NON]-j0[:,:,NON]),bone=rms(b-b0),
       bone_median_delta=bone_candidate[i]-bone_base[i],travel=float(tr[i]-.9*t0[i]),
       swing=float(sw[i]-.9*sw0[i]),penetration=float(pen[i]-p0[i]))
  records.extend(per);print(start+len(rr),'/',len(rows),flush=True)
 keys=list(records[0]['conditions']);metrics=list(records[0]['conditions'][keys[0]])
 stats={c:{k:ci([r['conditions'][c][k] for r in records]) for k in metrics} for c in keys}
 def diff(r,a,b,k):
  x,y=r['conditions'][a][k],r['conditions'][b][k]
  return x-y if x is not None and y is not None else None
 def interaction(r,k):
  a=diff(r,'posterior_actual','posterior_generic',k)
  b=diff(r,'constructive_actual','constructive_generic',k)
  return a-b if a is not None and b is not None else None
 paired={k:dict(plan_at_actual=ci([diff(r,'posterior_actual','constructive_actual',k) for r in records]),
  caption_at_constructive=ci([diff(r,'constructive_actual','constructive_generic',k) for r in records]),
  interaction=ci([interaction(r,k) for r in records])) for k in metrics}
 out=dict(n=len(records),stats=stats,paired=paired,scope='Exploratory 12 development sources. Same geometry and noise; one constructive plan versus a fixed posterior path. Not confirmation.')
 dump(STORE/'structured_condition_factorial_cases.json',records)
 dump(HERE/'results/structured_condition_factorial.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
