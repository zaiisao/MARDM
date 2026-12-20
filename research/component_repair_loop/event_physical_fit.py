"""Refit the physical output readout on event-conditioned native commitments."""
from common import *
from physical_target_projected import decoder
from physical_direct import observe,NON
import argparse

def load(split,dev):
 files=sorted((STORE/f'event_commit_features_{split}').glob('*.pt'))
 expected={'train':32,'calibration':8,'development':6}[split]
 assert len(files)==expected,(split,len(files),expected)
 parts=[torch.load(p,map_location='cpu',weights_only=True) for p in files]
 out={k:torch.cat([v[k] for v in parts]).to(dev) for k in ('x','features','valid','length','states','geometry')}
 out['ids']=[i for v in parts for i in v['ids']]
 out['m']=torch.tensor(np.load(DATA/'Mean.npy'),device=dev).float()
 out['sd']=torch.tensor(np.load(DATA/'Std.npy'),device=dev).float()
 return out
def terms(ae,d,w,ix):
 x,f,valid,l,st,g=[d[k][ix] for k in ('x','features','valid','length','states','geometry')]
 m,sd=d['m'],d['sd']
 with torch.no_grad():s0,j0,tr0,sw0,has,b0=observe(ae,x,l,st,g,m,sd)
 s,j,tr,sw,_,bone=observe(ae,x+(f@w)*valid[...,None],l,st,g,m,sd)
 fr=torch.arange(196,device=x.device)[None]<l[:,None]
 def rms(v):return (((v.square().mean(tuple(range(2,v.ndim)))*fr).sum(-1)/l)+1e-12).sqrt()
 root=rms(j[:,:,0:1]-j0[:,:,0:1]);non=rms(j[:,:,NON]-j0[:,:,NON])
 height=rms(j[:,:,[7,8,10,11],1]-j0[:,:,[7,8,10,11],1])
 bd=((bone-b0).abs()*fr[...,None]).amax((1,2))
 viol=torch.stack((root/.005-1,non/.005-1,bd/.01-1,height/.005-1,
   (.9*tr0-tr)/tr0.clamp_min(.01),(.9*sw0-sw)/sw0.clamp_min(.01)),1)
 return s/s0.clamp_min(1e-6),viol,has,root,non,bd,height,tr-.9*tr0,sw-.9*sw0

def fit(mode,steps):
 torch.set_num_threads(2);torch.manual_seed(20261233);dev=device();ae=decoder().to(dev)
 d=load('train',dev)
 w0=torch.load(STORE/'native_commit_calibrated.pt',map_location=dev,weights_only=True)['w']
 p=torch.load(STORE/'physical_root_projector.pt',map_location=dev,weights_only=True)
 raw=torch.nn.Parameter(torch.zeros_like(w0));opt=torch.optim.Adam([raw],lr=.0005)
 dual=torch.zeros(6,device=dev);rng=np.random.default_rng(20261233);hist=[]
 for it in range(steps):
  ix=np.arange(4) if mode=='control' else rng.choice(len(d['x']),4,replace=False)
  w=w0+raw@p;ratio,v,has,root,non,bd,ht,*_=terms(ae,d,w,ix);pos=v.clamp_min(0)
  loss=(ratio*has).sum()/has.sum().clamp_min(1)+(pos.square().mean(0)+dual*pos.mean(0)).sum()
  opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_([raw],1.)
  if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
  opt.step();dual=(dual+.02*v.detach().mean(0)).clamp(0,20)
  if it==0 or (it+1)%25==0:
   row=dict(step=it+1,ratio=float(ratio[has].mean()),root=float(root.mean()),height=float(ht.mean()),gradient=float(norm))
   hist.append(row);print(mode,row,flush=True)
 path=STORE/f'event_physical_{mode}.pt';torch.save(dict(w=(w0+raw@p).detach().cpu()),path)
 dump(HERE/f'results/event_physical_{mode}_train.json',dict(steps=steps,history=hist,sha256=sha(path)))

@torch.no_grad()
def calibrate():
 torch.set_num_threads(2);dev=device();ae=decoder().to(dev);d=load('calibration',dev)
 w=torch.load(STORE/'event_physical_fit.pt',map_location=dev,weights_only=True)['w']
 rng=np.random.default_rng(20261234);boot=rng.integers(len(d['x']),size=(2000,len(d['x'])))
 def stats(a):
  vals=[]
  for i in range(0,len(d['x']),4):
   ix=np.arange(i,min(i+4,len(d['x'])))
   ratio,v,has,root,non,bd,ht,tr,sw=terms(ae,d,w*a,ix)
   vals.append(torch.stack((ratio.clamp_min(0).sqrt(),root,non,bd,ht,tr,sw),1).cpu())
  v=torch.cat(vals).numpy();z=v[boot].mean(1)
  return dict(mean=v.mean(0),lower=np.quantile(z,.05,axis=0),upper=np.quantile(z,.95,axis=0))
 def ok(v):return bool(v['upper'][1]<=.005 and v['upper'][2]<=.005 and v['upper'][3]<=.01 and
  v['upper'][4]<=.005 and v['lower'][5]>=0 and v['lower'][6]>=0)
 full=stats(1.)
 if ok(full):alpha=1.;best=full
 else:
  lo,hi=0.,1.;best=stats(0.)
  for _ in range(12):
   mid=(lo+hi)/2;v=stats(mid)
   if ok(v):lo=mid;best=v
   else:hi=mid
  alpha=lo
 dest=STORE/'event_physical_calibrated.pt';torch.save(dict(w=(w*alpha).cpu()),dest)
 out=dict(alpha=alpha,full={k:v.tolist() for k,v in full.items()},calibrated={k:v.tolist() for k,v in best.items()},
  columns=['speed_ratio','root','noncontact','bone_max','height','travel_margin','swing_margin'],sha256=sha(dest))
 dump(HERE/'results/event_physical_calibration.json',out);print(json.dumps(out),flush=True)

@torch.no_grad()
def evaluate():
 torch.set_num_threads(2);dev=device();ae=decoder().to(dev);d=load('development',dev)
 ws={k:torch.load(STORE/p,map_location=dev,weights_only=True)['w'] for k,p in
  [('old','native_commit_calibrated.pt'),('new','event_physical_calibrated.pt')]}
 vals={k:[] for k in ws}
 for i in range(0,len(d['x']),4):
  ix=np.arange(i,min(i+4,len(d['x'])))
  for k,w in ws.items():
   ratio,_,has,root,non,bd,ht,tr,sw=terms(ae,d,w,ix)
   for j in range(len(ix)):
    if has[j]:vals[k].append(dict(reduction=float(1-ratio[j].clamp_min(0).sqrt()),root=float(root[j]),
     noncontact=float(non[j]),bone=float(bd[j]),height=float(ht[j]),travel=float(tr[j]),swing=float(sw[j])))
 out={k:{m:ci([r[m] for r in v]) for m in v[0]} for k,v in vals.items()}
 n=out['new'];out['gate_pass']=bool(n['reduction']['mean']>=.1 and n['reduction']['ci95'][0]>0 and
  n['root']['mean']<=.005 and n['noncontact']['mean']<=.005 and n['bone']['mean']<=.01 and
  n['height']['mean']<=.005 and n['travel']['mean']>=0 and n['swing']['mean']>=0)
 out['scope']='Feedback-free event-conditioned native commitments; actual combined native gate remains required.'
 dump(HERE/'results/event_physical_development.json',out);dump(STORE/'event_physical_development_cases.json',vals);print(json.dumps(out),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['control','fit','calibrate','evaluate']);p.add_argument('--steps',type=int,default=300);a=p.parse_args()
 calibrate() if a.stage=='calibrate' else evaluate() if a.stage=='evaluate' else fit(a.stage,a.steps)
