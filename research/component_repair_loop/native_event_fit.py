"""Fit a bounded event readout directly on frozen native plan rollouts."""
from common import *
from physical_target_projected import decoder
from physical_direct import NON,BONES
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,classify_contact_transitions
from utils.motion_process import recover_from_ric
import argparse

def decode(ae,x,l,st,g,m,sd):
 b=len(x);ll=l.repeat_interleave(4);gg=g.repeat_interleave(4,0)
 ss=st.reshape(-1,2,196);z=x.reshape(-1,49,512)
 y=ae.decode_for_valid_lengths(z.transpose(1,2),ll//4)
 y=torch.nn.functional.pad(y,(0,0,0,196-y.shape[1]))
 j=recover_from_ric(y*sd+m,22);a,t,_=feet_from_world_joints(j)
 pts=support_point_positions(a.reshape(-1,196,3),t.reshape(-1,196,3),gg.reshape(-1,6)).reshape(-1,2,196,3,3)
 low=pts[...,1].amin(-1)
 dest=support_indices(ss[:,:,1:])[...,None,None].expand(-1,-1,-1,1,3)
 vel=(pts[:,:,1:].gather(3,dest)-pts[:,:,:-1].gather(3,dest)).squeeze(3)*20
 speed=vel[...,[0,2]].norm(dim=-1)
 valid=torch.arange(195,device=x.device)[None,None,:]+1<ll[:,None,None]
 stick=(classify_contact_transitions(ss[:,:,:-1],ss[:,:,1:])==0)&valid
 air=(ss[:,:,:-1]==0)&(ss[:,:,1:]==0)&valid
 def mean(v,mask):return (v*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
 s=mean(speed,stick);sw=mean(speed,air)
 tr=(j[:,1:,0][:,:,[0,2]]-j[:,:-1,0][:,:,[0,2]]).norm(dim=-1)
 tr=(tr*valid[:,0]).sum(-1)
 bi=BONES.to(x.device);bone=(j[:,:,bi[:,0]]-j[:,:,bi[:,1]]).norm(dim=-1)
 fr=torch.arange(196,device=x.device)[None]<ll[:,None]
 pen=(torch.relu(-low)*fr[:,None]).amax((1,2))
 def shape(v):return v.reshape(b,4,*v.shape[1:])
 return tuple(shape(v) for v in (low,j,bone,s,tr,sw,pen))

def load(split,dev,ae):
 n={'train':8,'calibration':4,'development':6}[split]
 files=sorted((STORE/f'native_event_fit_cache_{split}').glob('*.pt'));assert len(files)==n
 parts=[torch.load(p,map_location='cpu',weights_only=True) for p in files]
 d={k:torch.cat([p[k] for p in parts]).to(dev) for k in ('x','f','states','target','geometry','length')}
 d['ids']=[v for p in parts for v in p['ids']]
 d['m']=torch.tensor(np.load(DATA/'Mean.npy'),device=dev).float()
 d['sd']=torch.tensor(np.load(DATA/'Std.npy'),device=dev).float()
 return d

def terms(ae,d,w,ix):
 x,f,st,h,g,l=[d[k][ix] for k in ('x','f','states','target','geometry','length')]
 m,sd=d['m'],d['sd'];fr=torch.arange(196,device=x.device)[None]<l[:,None]
 valid=torch.arange(49,device=x.device)[None]<l[:,None]//4
 with torch.no_grad():low0,j0,b0,s0,tr0,sw0,pen0=decode(ae,x,l,st,g,m,sd)
 pred=x+(f@w)*valid[:,None,:,None]
 low,j,b,s,tr,sw,pen=decode(ae,pred,l,st,g,m,sd)
 target=torch.stack((h[:,0]-h[:,1],h[:,2]-h[:,3]),1)
 diff=torch.stack((low[:,0]-low[:,1],low[:,2]-low[:,3]),1)
 diff0=torch.stack((low0[:,0]-low0[:,1],low0[:,2]-low0[:,3]),1)
 den=(target.square()*fr[:,None,None]).sum((1,2,3)).clamp_min(1e-7)
 err=((diff-target).square()*fr[:,None,None]).sum((1,2,3))/den
 err0=((diff0-target).square()*fr[:,None,None]).sum((1,2,3))/den
 numerator=((diff-diff0)*target*fr[:,None,None]).sum(dim=(2,3))
 denominator=(target.square()*fr[:,None,None]).sum(dim=(2,3)).clamp_min(1e-7)
 align=numerator/denominator
 def rms(v):
  v2=v.square().mean(dim=tuple(range(3,v.ndim)))
  mse=(v2*fr[:,None]).sum(-1)/l[:,None]
  return (mse+1e-12).sqrt().mean(1)
 root=rms(j[:,:,:,0:1]-j0[:,:,:,0:1]);non=rms(j[:,:,:,NON]-j0[:,:,:,NON])
 bd=((b-b0).abs()*fr[:,None,:,None]).amax((1,2,3))
 speed=(s-s0).mean(1);penetration=(pen-pen0).amax(1)
 travel=(tr-.9*tr0).mean(1);swing=(sw-.9*sw0).mean(1)
 v=torch.stack((root/.005-1,non/.005-1,bd/.01-1,(speed-.05)/.05,
  (penetration-.01)/.01,-travel/tr0.mean(1).clamp_min(.01),-swing/sw0.mean(1).clamp_min(.01)),1)
 return err,err0,align,v,root,non,bd,speed,penetration,travel,swing

def fit(steps):
 torch.set_num_threads(2);dev=device();torch.manual_seed(20261237);ae=decoder().to(dev);d=load('train',dev,ae)
 p=torch.load(STORE/'physical_root_projector.pt',map_location=dev,weights_only=True)
 raw=torch.nn.Parameter(torch.zeros(224,512,device=dev));opt=torch.optim.Adam([raw],lr=.0001)
 dual=torch.zeros(7,device=dev);rng=np.random.default_rng(20261237);hist=[]
 for it in range(steps):
  ix=rng.choice(len(d['x']),2,replace=False);w=raw@p
  err,_,al,v,root,non,bd,*_=terms(ae,d,w,ix);pos=v.clamp_min(0)
  loss=err.mean()+(pos.square().mean(0)+dual*pos.mean(0)).sum()
  opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_([raw],1.)
  if not torch.isfinite(gn):raise RuntimeError('Nonfinite event gradient')
  opt.step();dual=(dual+.02*v.detach().mean(0)).clamp(0,20)
  if it==0 or (it+1)%25==0:
   row=dict(step=it+1,error=float(err.mean()),alignment=al.mean(0).tolist(),root=float(root.mean()),gradient=float(gn))
   hist.append(row);print(row,flush=True)
 path=STORE/'native_event_fit.pt';torch.save(dict(w=(raw@p).detach().cpu()),path)
 dump(HERE/'results/native_event_fit_train.json',dict(steps=steps,history=hist,sha256=sha(path)))

@torch.no_grad()
def evaluate(split,scale=1.,save=False):
 torch.set_num_threads(2);dev=device();ae=decoder().to(dev);d=load(split,dev,ae)
 w=torch.load(STORE/'native_event_calibrated.pt',map_location=dev,weights_only=True)['w']*scale
 rows=[]
 for i in range(0,len(d['x']),2):
  ix=np.arange(i,min(i+2,len(d['x'])))
  err,err0,al,v,root,non,bd,sp,pen,tr,sw=terms(ae,d,w,ix)
  for j,k in enumerate(ix):
   rows.append(dict(id=d['ids'][k],gain=float(1-err[j]/err0[j].clamp_min(1e-7)),
    timing=float(al[j,0]),laterality=float(al[j,1]),root=float(root[j]),noncontact=float(non[j]),
    bone=float(bd[j]),speed_change=float(sp[j]),penetration=float(pen[j]),travel=float(tr[j]),swing=float(sw[j])))
 out={k:ci([r[k] for r in rows]) for k in rows[0] if k!='id'}
 out['gate_pass']=bool(out['gain']['mean']>=.2 and out['gain']['ci95'][0]>0 and
  out['root']['mean']<=.005 and out['noncontact']['mean']<=.005 and out['bone']['mean']<=.01 and
  out['timing']['mean']>=.05 and out['timing']['ci95'][0]>0 and out['laterality']['mean']>=.05 and
  out['laterality']['ci95'][0]>0 and out['speed_change']['ci95'][1]<=.05 and out['penetration']['ci95'][1]<=.01 and
  out['travel']['mean']>=0 and out['swing']['mean']>=0)
 out['scope']='Matched native rollouts with feed-forward event residual, fixed event adapter and decoded readout. Cached context is unchanged.'
 if save:
  dump(STORE/f'native_event_{split}_cases.json',rows);dump(HERE/f'results/native_event_{split}.json',out);print(json.dumps(out),flush=True)
 return out

@torch.no_grad()
def calibrate():
 # Preserve the same per-source bounds on a disjoint training calibration panel.
 torch.set_num_threads(2);dev=device();ae=decoder().to(dev);d=load('calibration',dev,ae)
 w=torch.load(STORE/'native_event_fit.pt',map_location=dev,weights_only=True)['w']
 rng=np.random.default_rng(20261238);boot=rng.integers(len(d['x']),size=(2000,len(d['x'])))
 def stats(a):
  vals=[]
  for i in range(0,len(d['x']),2):
   ix=np.arange(i,min(i+2,len(d['x'])))
   _,_,_,_,r,n,b,s,p,t,sw=terms(ae,d,w*a,ix)
   vals.append(torch.stack((r,n,b,s,p,t,sw),1).cpu())
  v=torch.cat(vals).numpy();z=v[boot].mean(1)
  return np.quantile(z,.05,axis=0),np.quantile(z,.95,axis=0)
 def ok(a):
  lo,hi=stats(a)
  return bool(hi[0]<=.005 and hi[1]<=.005 and hi[2]<=.01 and hi[3]<=.05 and hi[4]<=.01 and lo[5]>=0 and lo[6]>=0)
 if ok(1.):alpha=1.
 else:
  lo,hi=0.,1.
  for _ in range(12):
   mid=(lo+hi)/2
   if ok(mid):lo=mid
   else:hi=mid
  alpha=lo
 dest=STORE/'native_event_calibrated.pt';torch.save(dict(w=(w*alpha).cpu()),dest)
 dump(HERE/'results/native_event_calibration.json',dict(alpha=alpha,sha256=sha(dest),bounds='One-sided 95% source-bootstrap preservation on 16 disjoint training sources'))
 print('alpha',alpha,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','calibrate','evaluate']);p.add_argument('--steps',type=int,default=300);a=p.parse_args()
 if a.stage=='fit':fit(a.steps)
 elif a.stage=='calibrate':calibrate()
 else:evaluate('development',save=True)
