"""Evaluate the t=0 head residual during complete native DDPM and MAR sampling."""
from common import *
from generator import setup
from event_plan import install as event_install,features as event_features
from temporal_plan import ordered
from native_event_physical_features import features as physical_features
from native_oracle_horizontal_contract import decode,observe_y
from native_absolute_event_fit import height_features
from native_head_fit import predict
from event_plan_feasible import plans
from physical_direct import NON
from diagnostics.motion_metrics import event_error
import contextlib,argparse

@contextlib.contextmanager
def install(model,weights):
 net=model.DiffMLPs.net;orig=net.forward
 def corrected(x,t,c):
  if not bool((t==0).all()):return orig(x,t,c=c)
  vals=[];hook=net.final_layer.linear.register_forward_pre_hook(lambda mod,args:vals.append(args[0].detach()))
  try:y=orig(x,t,c=c)
  finally:hook.remove()
  return y+predict(vals[0],weights)
 net.forward=corrected
 try:yield
 finally:net.forward=orig

@torch.inference_mode()
def main(split):
 torch.set_num_threads(2);d,model,post,ae=setup()
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 dw=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 fw=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 head=torch.load(STORE/'native_head_expanded_fit.pt',map_location=d,weights_only=True)
 rows=read(HERE/'manifests/physical_confirmation_P.json')['rows'] if split=='confirmation_P' else read(HERE/'manifests/splits.json')['splits']['development'][:24]
 folder=STORE/f'native_head_expanded_rollout_{split}';folder.mkdir(exist_ok=True);records=[]
 for start in range(0,len(rows),4):
  path=folder/f'{start:04d}.json'
  if path.exists():records.extend(read(path));continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  g,_=post.geometry_encoder(a,t,l.repeat_interleave(2),side);gc=g.reshape(-1,2,6)
  states,_=plans(l,d);res=[dict(id=r['source_id'],plans=[]) for r in rr]
  for mode,st in states.items():
   outputs=[]
   for repaired in (False,True):
    torch.manual_seed(2026123270+start)
    with (install(model,head) if repaired else contextlib.nullcontext()):
     with event_install(model,st,ew):
      lat=model.generate(['A person is on a level floor.']*len(rr),l//4,18,1,
       geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())]).transpose(1,2)
    nt=lat.shape[1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
    ef=event_features(ordered(st[:,:,:4*nt],nt))
    lat=lat+((ef@(dw+nw))*valid[...,None])
    full=torch.nn.functional.pad(lat,(0,0,0,49-nt))
    pf=physical_features(ae,full,l,st,gc,m,sd)
    full=full+((pf@fw)*(torch.arange(49,device=d)[None]<l[:,None]//4)[...,None])
    outputs.append(observe_y(decode(ae,full,l),l,st,gc,m,sd))
   low0,j0,b0,s0,t0,sw0,p0=outputs[0];low,j,b,s,tr,sw,pen=outputs[1]
   for i,n in enumerate(l.tolist()):
    def rms(v):return float(v[i,:n].square().mean().sqrt())
    ref=(st[i,:,:n]!=0).cpu().numpy()
    ev=event_error(ref,(low[i,:,:n].abs()<=.04).cpu().numpy())
    ev0=event_error(ref,(low0[i,:,:n].abs()<=.04).cpu().numpy())
    res[i]['plans'].append(dict(f1=ev[1],error=ev[0],base_f1=ev0[1],base_error=ev0[0],
     speed_ratio=float(s[i]/s0[i].clamp_min(1e-6)),root=rms(j[:,:,0:1]-j0[:,:,0:1]),
     non=rms(j[:,:,NON]-j0[:,:,NON]),bone=rms(b-b0),travel=float(tr[i]-.9*t0[i]),
     swing=float(sw[i]-.9*sw0[i]),penetration=float(pen[i]-p0[i])))
  for r in res:r.update({k:float(np.mean([v[k] for v in r['plans']])) for k in r['plans'][0]})
  dump(path,res);records.extend(res);print(split,start+len(rr),'/',len(rows),flush=True)
 keys=[k for k in records[0] if k not in ('id','plans')]
 stats={k:ci([r[k] for r in records]) for k in keys}
 dif={k:ci([r[k]-r['base_'+k] for r in records]) for k in ('f1','error')}
 ok=bool(stats['f1']['mean']>=.5 and stats['error']['mean']<=.1 and dif['f1']['ci95'][0]>0 and
  stats['speed_ratio']['mean']<=1.05 and stats['root']['mean']<=.005 and stats['non']['mean']<=.005 and
  stats['bone']['mean']<=.003 and stats['travel']['mean']>=0 and stats['swing']['mean']>=0 and
  stats['penetration']['ci95'][1]<=.01)
 out=dict(n=len(records),stats=stats,paired=dif,gate_pass=ok,
  scope='Native CFG1 with t=0 denoiser-head residual and existing frozen event/physical baseline. No new terminal correction.')
 dump(HERE/f'results/native_head_expanded_rollout_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','confirmation_P']);main(p.parse_args().split)
