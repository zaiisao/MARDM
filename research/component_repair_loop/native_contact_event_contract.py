"""Measure absolute event execution under native sampling on fresh constructive plans."""
from common import *
from generator import setup
from event_plan import install as event_install, features as event_features
from temporal_plan import ordered
from native_event_physical_features import features as physical_features
from event_plan_feasible import plans
from diagnostics.motion_metrics import metrics
from contextlib import nullcontext

@torch.inference_mode()
def main():
 torch.set_num_threads(2);d,model,post,ae=setup()
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 pw=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 fw=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 rows=read(HERE/'manifests/physical_confirmation_N.json')['rows']
 folder=STORE/'native_contact_event_contract_N';folder.mkdir(exist_ok=True)
 records=[]
 for start in range(0,len(rows),4):
  path=folder/f'{start:04d}.json'
  if path.exists():records.extend(read(path));continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  g,_=post.geometry_encoder(a,t,l.repeat_interleave(2),side);gc=g.reshape(-1,2,6)
  states,_=plans(l,d);res={label:{} for label in ('P0','event','combined')}
  for mode,st in states.items():
   for label in ('P0','event','combined'):
    if label=='combined':
     lat=event_lat.clone();nt=lat.shape[-1]
     valid=torch.arange(nt,device=d)[None]<l[:,None]//4
     full=torch.nn.functional.pad(lat.transpose(1,2),(0,0,0,49-nt))
     pf=physical_features(ae,full,l,st,gc,m,sd)
     lat=lat+(pf[:,:nt]@fw*valid[...,None]).transpose(1,2)
    else:
     torch.manual_seed(2026123000+start)
     with (event_install(model,st,ew) if label=='event' else nullcontext()):
      lat=model.generate(['A person is on a level floor.']*len(rr),l//4,18,1,
       geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())])
     if label=='event':
      nt=lat.shape[-1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
      f=event_features(ordered(st[:,:,:4*nt],nt))
      lat=lat+((f@(pw+nw))*valid[...,None]).transpose(1,2);event_lat=lat.clone()
    yy=ae.decode_for_valid_lengths(lat,l//4)
    yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
    ms=metrics(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu())
    res[label][mode]=[{k:v[k] for k in ('event_error_s','event_f1_100ms','contact_proxy_f1',
     'grounded_fraction','prescribed_contact_fraction','penetration_max_m')} for v in ms]
  batch=[dict(id=r['source_id'],arms={label:{mode:vals[i] for mode,vals in modes.items()}
   for label,modes in res.items()}) for i,r in enumerate(rr)]
  dump(path,batch);records.extend(batch);print(start+len(rr),'/',len(rows),flush=True)
 def val(r,label,k,mode=None):
  vals=[v[k] for name,v in r['arms'][label].items() if (mode is None or name==mode) and v[k] is not None]
  return float(np.mean(vals)) if vals else None
 keys=('event_error_s','event_f1_100ms','contact_proxy_f1','grounded_fraction','prescribed_contact_fraction','penetration_max_m')
 levels={label:{k:ci([v for r in records if (v:=val(r,label,k)) is not None]) for k in keys}
  for label in ('P0','event','combined')}
 paired={}
 for base in ('P0','event'):
  paired[base]={}
  for k in keys:
   pairs=[(val(r,'combined',k),val(r,base,k)) for r in records]
   paired[base][k]=ci([a-b for a,b in pairs if a is not None and b is not None])
 byplan={mode:{k:ci([v for r in records if (v:=val(r,'combined',k,mode)) is not None]) for k in keys}
  for mode in ('early','late','left','right')}
 gate=bool(levels['combined']['event_f1_100ms']['mean']>=.5 and
  levels['combined']['event_error_s']['mean']<=.1 and paired['P0']['event_f1_100ms']['ci95'][0]>0)
 out=dict(n=len(records),levels=levels,paired=paired,combined_by_plan=byplan,event_gate_pass=gate,
  scope='Fixed geometry-based proxy, four constructive foot plans, neutral text. Movement preservation is evaluated separately on L and M.')
 dump(HERE/'results/native_contact_event_contract_N.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
