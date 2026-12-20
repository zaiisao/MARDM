"""Test structured residual encoding at native MAR commits."""
from common import *
from generator import setup
from event_plan import install as event_install,features as event_features
from temporal_plan import ordered
from native_event_physical_features import features as physical_features
from native_absolute_event_fit import height_features
from native_oracle_distill_expanded import predict
from native_oracle_horizontal_contract import decode,root_contract,observe_y
from native_joint_event_ladder import observe
from structured_latent_transfer import encode_valid
from bone_contract import project
from event_plan_feasible import plans
from physical_direct import NON
from diagnostics.motion_metrics import event_error
import contextlib,types,argparse

def encode_batch(ae,y,l):
 return torch.cat([encode_valid(ae,y[i:i+1],l[i:i+1]) for i in range(len(l))])

def corrected(ae,lat,l,st,g,m,sd,ef,weights,fw):
 nt=lat.shape[1];valid=torch.arange(nt,device=lat.device)[None]<l[:,None]//4
 full=torch.nn.functional.pad(lat+((ef@weights)*valid[...,None]),(0,0,0,49-nt))
 pf=physical_features(ae,full,l,st,g,m,sd)
 full=full+((pf@fw)*(torch.arange(49,device=lat.device)[None]<l[:,None]//4)[...,None])
 low,*_=observe(ae,full,l,st,g,m,sd)
 hf=height_features(low[:,None],st[:,None],l)[:,0]
 ep=torch.nn.functional.pad(ef,(0,0,0,49-nt))
 delta=predict(torch.cat((hf,ep,full),-1),corrected.model)*(torch.arange(49,device=lat.device)[None]<l[:,None]//4)[...,None]
 y0=decode(ae,full,l)
 target=project(root_contract(decode(ae,full+delta,l),y0),y0,m,sd)
 return encode_batch(ae,target,l)-encode_batch(ae,y0,l)

@contextlib.contextmanager
def feedback(model,ae,l,st,g,m,sd,weights,fw):
 original=model.forward_with_CFG;calls=[0]
 def wrapped(self,latents,*args,**kwargs):
  out=original(latents,*args,**kwargs);calls[0]+=1
  if calls[0]>=18:return out
  nt=out.shape[1];mask=kwargs['mask']
  ef=event_features(ordered(st[:,:,:4*nt],nt))
  delta=corrected(ae,out,l,st,g,m,sd,ef,weights,fw)[:,:nt]
  return out+delta*mask[...,None]
 model.forward_with_CFG=types.MethodType(wrapped,model)
 try:yield
 finally:model.forward_with_CFG=original

@torch.inference_mode()
def main():
 torch.set_num_threads(2);d,model,post,ae=setup()
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 dw=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 fw=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 corrected.model=torch.load(STORE/'native_structured_expanded_fit.pt',map_location=d,weights_only=True)
 rows=read(HERE/'manifests/splits.json')['splits']['development'][:8]
 records=[]
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  g,_=post.geometry_encoder(a,t,l.repeat_interleave(2),side);gc=g.reshape(-1,2,6)
  states,_=plans(l,d);res=[dict(id=r['source_id'],plans=[]) for r in rr]
  for mode,st in states.items():
   ys={}
   for label in ('baseline','terminal','feedback'):
    torch.manual_seed(2026123270+start)
    with event_install(model,st,ew):
     with (feedback(model,ae,l,st,gc,m,sd,dw+nw,fw) if label=='feedback' else contextlib.nullcontext()):
      lat=model.generate(['A person is on a level floor.']*len(rr),l//4,18,1,
       geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())]).transpose(1,2)
    nt=lat.shape[1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
    ef=event_features(ordered(st[:,:,:4*nt],nt))
    full=torch.nn.functional.pad(lat+((ef@(dw+nw))*valid[...,None]),(0,0,0,49-nt))
    pf=physical_features(ae,full,l,st,gc,m,sd)
    full=full+((pf@fw)*(torch.arange(49,device=d)[None]<l[:,None]//4)[...,None])
    if label!='baseline':full=full+corrected(ae,lat,l,st,gc,m,sd,ef,dw+nw,fw)
    ys[label]=observe_y(decode(ae,full,l),l,st,gc,m,sd)
   lo0,j0,b0,s0,t0,sw0,p0=ys['baseline']
   for label in ('terminal','feedback'):
    lo,j,b,s,tr,sw,pen=ys[label]
    for i,n in enumerate(l.tolist()):
     def rms(v):return float(v[i,:n].square().mean().sqrt())
     ev=event_error((st[i,:,:n]!=0).cpu().numpy(),(lo[i,:,:n].abs()<=.04).cpu().numpy())
     res[i]['plans'].append((label,dict(f1=ev[1],error=ev[0],speed_ratio=float(s[i]/s0[i].clamp_min(1e-6)),
      root=rms(j[:,:,0:1]-j0[:,:,0:1]),non=rms(j[:,:,NON]-j0[:,:,NON]),bone=rms(b-b0),
      travel=float(tr[i]-.9*t0[i]),swing=float(sw[i]-.9*sw0[i]),penetration=float(pen[i]-p0[i]))))
  for r in res:
   r['metrics']={label:{k:float(np.mean([v[k] for tag,v in r['plans'] if tag==label]))
    for k in r['plans'][0][1]} for label in ('terminal','feedback')}
  records.extend(res);print(start+len(rr),'/',len(rows),flush=True)
 stats={label:{k:ci([r['metrics'][label][k] for r in records]) for k in records[0]['metrics'][label]}
  for label in ('terminal','feedback')}
 a=stats['feedback'];ok=bool(a['f1']['mean']>=.5 and a['error']['mean']<=.1 and a['speed_ratio']['mean']<=1.05 and
  a['root']['mean']<=.005 and a['non']['mean']<=.005 and a['bone']['mean']<=.003 and
  a['travel']['mean']>=0 and a['swing']['mean']>=0 and a['penetration']['ci95'][1]<=.01)
 out=dict(n=len(records),stats=stats,gate_pass=ok,scope='Eight development sources, native MAR feedback vs terminal residual encoding. No fresh confirmation.')
 dump(STORE/'structured_latent_feedback_cases.json',records)
 dump(HERE/'results/structured_latent_feedback.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
