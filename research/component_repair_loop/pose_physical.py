"""Refit the physical output readout on event-conditioned native commitments."""
from common import *
from physical_target_projected import decoder
from physical_direct import observe,NON
import argparse

from pose_physical_data import load
from event_physical_mean_terms import terms

def fit(mode,steps):
 torch.set_num_threads(2);torch.manual_seed(20261233);dev=device();ae=decoder().to(dev)
 d=load('train',dev)
 base=torch.load(STORE/'event_physical_mean_calibrated.pt',map_location=dev,weights_only=True)['w']
 w0=torch.cat((base,torch.zeros(64,base.shape[-1],device=dev)),0)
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
 path=STORE/f'pose_physical_{mode}.pt';torch.save(dict(w=(w0+raw@p).detach().cpu()),path)
 dump(HERE/f'results/pose_physical_{mode}_train.json',dict(steps=steps,history=hist,sha256=sha(path)))

@torch.no_grad()
def calibrate():
 torch.set_num_threads(2);dev=device();ae=decoder().to(dev);d=load('calibration',dev)
 w=torch.load(STORE/'pose_physical_fit.pt',map_location=dev,weights_only=True)['w']
 rng=np.random.default_rng(20261234);boot=rng.integers(len(d['x']),size=(2000,len(d['x'])))
 def stats(a):
  vals=[]
  for i in range(0,len(d['x']),4):
   ix=np.arange(i,min(i+4,len(d['x'])))
   ratio,v,has,root,non,bd,ht,tr,sw=terms(ae,d,w*a,ix)
   vals.append(torch.stack((ratio.clamp_min(0),root,non,bd,ht,tr,sw),1).cpu())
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
 dest=STORE/'pose_physical_calibrated.pt';torch.save(dict(w=(w*alpha).cpu()),dest)
 out=dict(alpha=alpha,full={k:v.tolist() for k,v in full.items()},calibrated={k:v.tolist() for k,v in best.items()},
  columns=['speed_ratio','root','noncontact','bone_max','height','travel_margin','swing_margin'],sha256=sha(dest))
 dump(HERE/'results/pose_physical_calibration.json',out);print(json.dumps(out),flush=True)

@torch.no_grad()
def evaluate():
 torch.set_num_threads(2);dev=device();ae=decoder().to(dev);d=load('development',dev)
 ws={k:torch.load(STORE/p,map_location=dev,weights_only=True)['w'] for k,p in
  [('old','event_physical_mean_calibrated.pt'),('new','pose_physical_calibrated.pt')]}
 vals={k:[] for k in ws}
 for i in range(0,len(d['x']),4):
  ix=np.arange(i,min(i+4,len(d['x'])))
  for k,w in ws.items():
   if w.shape[0]==16:w=torch.cat((w,torch.zeros(64,w.shape[-1],device=dev)),0)
   ratio,_,has,root,non,bd,ht,tr,sw=terms(ae,d,w,ix)
   for j in range(len(ix)):
    if has[j]:vals[k].append(dict(reduction=float(1-ratio[j].clamp_min(0)),root=float(root[j]),
     noncontact=float(non[j]),bone=float(bd[j]),height=float(ht[j]),travel=float(tr[j]),swing=float(sw[j])))
 out={k:{m:ci([r[m] for r in v]) for m in v[0]} for k,v in vals.items()}
 n=out['new'];out['gate_pass']=bool(n['reduction']['mean']>=.1 and n['reduction']['ci95'][0]>0 and
  n['root']['mean']<=.005 and n['noncontact']['mean']<=.005 and n['bone']['mean']<=.01 and
  n['height']['mean']<=.005 and n['travel']['mean']>=0 and n['swing']['mean']>=0)
 out['scope']='Mean-speed metric with valid-length decoding on event-conditioned native commitments. Native combined gate remains required.'
 dump(HERE/'results/pose_physical_development.json',out);dump(STORE/'pose_physical_development_cases.json',vals);print(json.dumps(out),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['control','fit','calibrate','evaluate']);p.add_argument('--steps',type=int,default=300);a=p.parse_args()
 calibrate() if a.stage=='calibrate' else evaluate() if a.stage=='evaluate' else fit(a.stage,a.steps)
