"""Fit the same physical readout on native committed-token contexts.

This is a frozen-rollout approximation. The native sampler is evaluated
separately with feedback enabled.
"""
from common import *
from physical_target_projected import decoder
from physical_direct import observe,NON
import argparse

def load(split,device,limit=None):
 files=sorted((STORE/f'native_commit_features_{split}').glob('*.pt'))
 if limit is not None:files=files[:(limit+3)//4]
 expected=(limit+3)//4 if limit is not None else (32 if split=='train' else 8 if split=='calibration' else 6)
 assert len(files)==expected,(split,len(files),expected)
 parts=[torch.load(f,map_location='cpu',weights_only=True) for f in files]
 d={k:torch.cat([v[k] for v in parts]).to(device) for k in ('x','features','valid','length','states','geometry')}
 d['ids']=[s for v in parts for s in v['ids']]
 d['m']=torch.tensor(np.load(DATA/'Mean.npy'),device=device).float()
 d['sd']=torch.tensor(np.load(DATA/'Std.npy'),device=device).float()
 return d

def terms(ae,d,w,ix):
 x,f,valid,l,st,g=[d[k][ix] for k in ('x','features','valid','length','states','geometry')]
 m,sd=d['m'],d['sd']
 with torch.no_grad():s0,j0,tr0,sw0,has,b0=observe(ae,x,l,st,g,m,sd)
 delta=(f@w)*valid[...,None]
 s,j,tr,sw,_,bone=observe(ae,x+delta,l,st,g,m,sd)
 fr=torch.arange(196,device=x.device)[None]<l[:,None]
 def rms(v):return (((v.square().mean(tuple(range(2,v.ndim)))*fr).sum(-1)/l)+1e-12).sqrt()
 root=rms(j[:,:,0:1]-j0[:,:,0:1]);non=rms(j[:,:,NON]-j0[:,:,NON])
 bd=((bone-b0).abs()*fr[...,None]).amax((1,2))
 viol=torch.stack((root/.005-1,non/.005-1,bd/.01-1,
   (.9*tr0-tr)/tr0.clamp_min(.01),(.9*sw0-sw)/sw0.clamp_min(.01)),1)
 return s/s0.clamp_min(1e-6),viol,has,root,non,bd,tr-.9*tr0,sw-.9*sw0

def train(mode,steps):
 torch.set_num_threads(2);torch.manual_seed(20261230)
 device=torch.device('cuda:0') if torch.cuda.is_available() else None
 if device is None:raise RuntimeError('Native fit requires CUDA')
 d=load('train',device,4 if mode=='control' else None);ae=decoder().to(device)
 w0=torch.load(STORE/'physical_velocity_features_constrained.pt',map_location=device,weights_only=True)['w']
 P=torch.load(STORE/'physical_root_projector.pt',map_location=device,weights_only=True)
 raw=torch.nn.Parameter(torch.zeros_like(w0));opt=torch.optim.Adam([raw],lr=.0005)
 dual=torch.zeros(5,device=device);rng=np.random.default_rng(20261230);hist=[]
 for it in range(steps):
  ix=np.arange(4) if mode=='control' else rng.choice(len(d['x']),4,replace=False)
  w=w0+raw@P
  ratio,v,has,root,non,bd,*_=terms(ae,d,w,ix)
  pos=v.clamp_min(0)
  loss=(ratio*has).sum()/has.sum().clamp_min(1)+(pos.square().mean(0)+dual*pos.mean(0)).sum()
  opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_([raw],1.)
  if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
  opt.step();dual=(dual+.02*v.detach().mean(0)).clamp(0,20)
  if it==0 or (it+1)%25==0:
   row=dict(step=it+1,ratio=float(ratio[has].mean()) if has.any() else None,root_mm=float(root.mean()*1000),gradient=float(norm))
   hist.append(row);print(mode,row,flush=True)
 dest=STORE/f'native_commit_fit_{mode}.pt';torch.save(dict(w=(w0+raw@P).detach().cpu()),dest)
 dump(HERE/f'results/native_commit_fit_{mode}_train.json',dict(steps=steps,history=hist,sha256=sha(dest),device=str(device)))

@torch.no_grad()
def evaluate(mode='fit'):
 torch.set_num_threads(2);device=torch.device('cuda:0') if torch.cuda.is_available() else None
 if device is None:raise RuntimeError('Native fit screen requires CUDA')
 d=load('development',device);ae=decoder().to(device)
 path=STORE/'native_commit_calibrated.pt' if mode=='calibrated' else STORE/f'native_commit_fit_{mode}.pt'
 w=torch.load(path,map_location=device,weights_only=True)['w'];rows=[]
 for i in range(0,len(d['x']),4):
  ix=np.arange(i,min(i+4,len(d['x'])))
  ratio,v,has,root,non,bd,tr,sw=terms(ae,d,w,ix)
  for j,k in enumerate(ix):
   if has[j]:rows.append(dict(id=d['ids'][k],reduction=float(1-ratio[j].clamp_min(0).sqrt()),
    root=float(root[j]),noncontact=float(non[j]),bone=float(bd[j]),travel=float(tr[j]),swing=float(sw[j])))
 keys=('reduction','root','noncontact','bone','travel','swing')
 out={k:ci([r[k] for r in rows]) for k in keys}
 out['gate_pass']=bool(out['reduction']['mean']>=.1 and out['reduction']['ci95'][0]>0 and
  out['root']['mean']<=.005 and out['noncontact']['mean']<=.005 and out['bone']['mean']<=.01 and
  out['travel']['mean']>=0 and out['swing']['mean']>=0)
 out['scope']='Development native committed features, feedback-free assembled latent. Not native generation after repair.'
 dump(STORE/f'native_commit_{mode}_dev_cases.json',rows);dump(HERE/f'results/native_commit_{mode}_development.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['control','fit','evaluate']);p.add_argument('--steps',type=int,default=50);p.add_argument('--candidate',choices=['fit','calibrated'],default='fit');a=p.parse_args()
 evaluate(a.candidate) if a.mode=='evaluate' else train(a.mode,a.steps)
