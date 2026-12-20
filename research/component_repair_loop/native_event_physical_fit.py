"""Fit one terminal physical readout on the confirmed native-event output."""
from common import *
from event_physical_fit import load as load_base
from event_physical_mean_terms import terms
from native_event_physical_features import features
from physical_target_projected import decoder
import argparse

@torch.no_grad()
def load(split,d):
 z=load_base(split,d);ae=decoder().to(d)
 ew=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 from temporal_plan import ordered
 from event_plan import features as ef
 f=ef(ordered(z['states'],49))
 z['x']=z['x']+((f@(ew+nw))*z['valid'][...,None])
 z['features']=torch.cat([features(ae,z['x'][i:i+8],z['length'][i:i+8],z['states'][i:i+8],
  z['geometry'][i:i+8],z['m'],z['sd']) for i in range(0,len(z['x']),8)])
 return z

def fit(steps):
 torch.set_num_threads(2);torch.manual_seed(2026122063);d=device();ae=decoder().to(d);z=load('train',d)
 p=torch.load(STORE/'physical_root_projector.pt',map_location=d,weights_only=True)
 raw=torch.nn.Parameter(torch.zeros(16,512,device=d));opt=torch.optim.Adam([raw],lr=.0005)
 dual=torch.zeros(6,device=d);rng=np.random.default_rng(2026122063);hist=[]
 for it in range(steps):
  ix=rng.choice(len(z['x']),4,replace=False)
  ratio,v,has,root,non,bd,ht,*_=terms(ae,z,raw@p,ix)
  pos=v.clamp_min(0)
  loss=(ratio*has).sum()/has.sum().clamp_min(1)+(pos.square().mean(0)+dual*pos.mean(0)).sum()
  opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_([raw],1.)
  if not torch.isfinite(gn):raise RuntimeError('Nonfinite physical gradient')
  opt.step();dual=(dual+.02*v.detach().mean(0)).clamp(0,20)
  if it==0 or (it+1)%25==0:
   row=dict(step=it+1,ratio=float(ratio[has].mean()),root=float(root.mean()),height=float(ht.mean()),gradient=float(gn))
   hist.append(row);print(row,flush=True)
 path=STORE/'native_event_physical_fit.pt';torch.save(dict(w=(raw@p).detach().cpu()),path)
 dump(HERE/'results/native_event_physical_fit_train.json',dict(steps=steps,history=hist,sha256=sha(path)))

@torch.no_grad()
def calibrate():
 d=device();ae=decoder().to(d);z=load('calibration',d)
 w=torch.load(STORE/'native_event_physical_fit.pt',map_location=d,weights_only=True)['w']
 rng=np.random.default_rng(2026122064);boot=rng.integers(len(z['x']),size=(2000,len(z['x'])))
 def stats(a):
  vals=[]
  for i in range(0,len(z['x']),4):
   ix=np.arange(i,min(i+4,len(z['x'])))
   ratio,v,has,r,n,b,h,t,s=terms(ae,z,w*a,ix)
   vals.append(torch.stack((r,n,b,h,t,s),1).cpu())
  v=torch.cat(vals).numpy();b=v[boot].mean(1)
  return np.quantile(b,.05,axis=0),np.quantile(b,.95,axis=0)
 def ok(a):
  lo,hi=stats(a)
  return bool(hi[0]<=.005 and hi[1]<=.005 and hi[2]<=.01 and hi[3]<=.005 and lo[4]>=0 and lo[5]>=0)
 if ok(1.):alpha=1.
 else:
  lo,hi=0.,1.
  for _ in range(12):
   mid=(lo+hi)/2
   if ok(mid):lo=mid
   else:hi=mid
  alpha=lo
 path=STORE/'native_event_physical_calibrated.pt';torch.save(dict(w=(w*alpha).cpu()),path)
 dump(HERE/'results/native_event_physical_calibration.json',dict(alpha=alpha,sha256=sha(path)))
 print('alpha',alpha,flush=True)

@torch.no_grad()
def evaluate():
 d=device();ae=decoder().to(d);z=load('development',d)
 w=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 rows=[]
 for i in range(0,len(z['x']),4):
  ix=np.arange(i,min(i+4,len(z['x'])))
  ratio,v,has,r,n,b,h,t,s=terms(ae,z,w,ix)
  for k in range(len(ix)):
   rows.append(dict(id=z['ids'][ix[k]],eligible=bool(has[k]),reduction=float(1-ratio[k]) if has[k] else None,
    root=float(r[k]),noncontact=float(n[k]),bone=float(b[k]),height=float(h[k]),travel=float(t[k]),swing=float(s[k])))
 out={k:ci([r[k] for r in rows if r[k] is not None]) for k in rows[0] if k not in ('id','eligible')}
 out['gate_pass']=bool(out['reduction']['mean']>=.10 and out['reduction']['ci95'][0]>0 and
  out['root']['mean']<=.005 and out['noncontact']['mean']<=.005 and out['bone']['mean']<=.01 and
  out['height']['mean']<=.005 and out['travel']['mean']>=0 and out['swing']['mean']>=0)
 out['scope']='Cached native-event committed output, fixed constructive plans. Native generation confirmation is required.'
 dump(STORE/'native_event_physical_development_cases.json',rows)
 dump(HERE/'results/native_event_physical_development.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','calibrate','evaluate']);p.add_argument('--steps',type=int,default=300);a=p.parse_args()
 fit(a.steps) if a.stage=='fit' else calibrate() if a.stage=='calibrate' else evaluate()
