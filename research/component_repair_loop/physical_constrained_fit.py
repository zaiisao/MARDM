"""Fit the velocity readout directly in a decoder-root-projected subspace."""
from common import *
from physical_velocity_features import load,features,decoder,evaluate,NON
from physical_direct import observe
import argparse

def train(mode,steps):
 torch.set_num_threads(2);torch.manual_seed(20261222)
 ae=decoder();z,x,mask,st,g,lens,m,sd=load('train')
 f=torch.cat([features(ae,x[i:i+8],lens[i:i+8],st[i:i+8],g[i:i+8],m,sd)
  for i in range(0,len(x),8)])
 P=torch.load(STORE/'physical_root_projector.pt',weights_only=True)
 raw=torch.nn.Parameter(torch.load(STORE/'physical_velocity_features.pt',weights_only=True)['w'].clone())
 opt=torch.optim.Adam([raw],lr=.0005);dual=torch.zeros(5);rng=np.random.default_rng(20261222);hist=[]
 fixed=np.array([i for i in range(len(x)) if mask[i].any()][:4])
 for it in range(steps):
  ix=fixed if mode=='control' else rng.choice(len(x),4,replace=False)
  xx,ss,gg,ll,mm,ff=[v[ix] for v in (x,st,g,lens,mask,f)]
  with torch.no_grad():s0,j0,tr0,sw0,has,b0=observe(ae,xx,ll,ss,gg,m,sd)
  delta=(ff@(raw@P))*mm[...,None]
  s,j,tr,sw,_,bone=observe(ae,xx+delta,ll,ss,gg,m,sd)
  fr=torch.arange(196)[None]<ll[:,None]
  def rms(v):return (((v.square().mean(tuple(range(2,v.ndim)))*fr).sum(-1)/ll)+1e-12).sqrt()
  root=rms(j[:,:,0:1]-j0[:,:,0:1]);non=rms(j[:,:,NON]-j0[:,:,NON])
  bd=((bone-b0).abs()*fr[...,None]).amax((1,2))
  viol=torch.stack((root/.005-1,non/.005-1,bd/.01-1,
    (.9*tr0-tr)/tr0.clamp_min(.01),(.9*sw0-sw)/sw0.clamp_min(.01)),1)
  ratio=s/s0.clamp_min(1e-6)
  pos=viol.clamp_min(0)
  loss=(ratio*has).sum()/has.sum().clamp_min(1)+(pos.square().mean(0)+dual*pos.mean(0)).sum()
  opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_([raw],1.)
  if not torch.isfinite(norm):raise RuntimeError('nonfinite')
  opt.step();dual=(dual+.02*viol.detach().mean(0)).clamp(0,20)
  if it==0 or (it+1)%25==0:
   row=dict(step=it+1,ratio=float(ratio[has].mean()) if has.any() else None,
     root_mm=float(root.mean()*1000),gradient=float(norm))
   hist.append(row);print(mode,row,flush=True)
 dest=STORE/('physical_velocity_features_constrained.pt' if mode=='fit' else 'physical_constrained_control.pt')
 torch.save(dict(w=(raw@P).detach()),dest)
 dump(HERE/f'results/physical_constrained_{mode}_train.json',dict(history=hist,steps=steps,sha256=sha(dest)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['control','fit','evaluate']);p.add_argument('--steps',type=int,default=50);a=p.parse_args()
 if a.mode=='evaluate':evaluate('_constrained')
 else:train(a.mode,a.steps)
