"""Frozen decoder directional probes on fixed planted windows; no weight updates."""
import sys,json,csv,functools,argparse
from pathlib import Path
import numpy as np
import torch
from scipy.fft import dct,dst
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from utils.cawd import cawd_to_world_joints
from utils.motion_process import recover_from_ric
from common import SOURCE,arm_dir,panels,stats,normalized,unnormalize
import motion67 as m
import panel

class Centre(torch.autograd.Function):
 @staticmethod
 def forward(ctx,y):
  p=m._inverse_centre(y.detach().cpu().double().numpy())
  ctx.p=p
  return torch.as_tensor(p,device=y.device,dtype=y.dtype)
 @staticmethod
 def backward(ctx,g):
  return torch.as_tensor(m.centre_vjp(ctx.p,g.detach().cpu().double().numpy()),device=g.device,dtype=g.dtype)

@functools.lru_cache(maxsize=32)
def matrices(n,device,dtype):
 def ten(a):return torch.as_tensor(a,device=device,dtype=dtype)
 return ten(dct(np.eye(n),type=2,norm='ortho',axis=0)),ten(dst(np.eye(2*n),type=1,norm='ortho',axis=0))

def B(x,l,inv=False):
 n=len(x);c,_=matrices(n,x.device,x.dtype)
 w=torch.hypot(x.new_tensor(l),2*torch.sin(torch.pi*torch.arange(n,device=x.device,dtype=x.dtype)/(2*n)))
 sh=x.shape;v=c@x.reshape(n,-1)
 v=v/w[:,None] if inv else v*w[:,None]
 return (c.T@v).reshape(sh)

def pinned(x,inv=False):
 n=len(x);_,s=matrices(n,x.device,x.dtype)
 z=torch.cat([x,x.flip([0])]);w=torch.hypot(x.new_tensor(.015),2*torch.sin(torch.pi*(1+torch.arange(2*n,device=x.device,dtype=x.dtype))/(4*n+2)))
 u=s@z;u=u/w[:,None] if inv else u*w[:,None]
 return (s@u)[:n]

def undo(y):
 x=-y.clone();x[-1]=x[-1]*10
 # Reverse recurrence via triangular solve.
 n=len(x);i=torch.arange(n,device=x.device);delta=i[None,:]-i[:,None]
 a=torch.where(delta>=0,0.9**delta.clamp(min=0).to(x.dtype),0.)
 return (a@x.reshape(n,-1)).reshape_as(x)

def world67(y):
 n=len(y);r=torch.cat([y.new_zeros((1,2)),pinned(B(y[:,1:3],1.,True),True)])
 d=r[1:]-r[:-1]
 z=y[:,4:].reshape(n,21,3).clone()
 u=(z[:,m.TOE]+z[:,m.ANKLE])/2
 v=B((z[:,m.TOE]-z[:,m.ANKLE])/2,.25,True)
 c=Centre.apply(u)
 # Avoid in-place modifications of tensors saved for backward.
 shift=(r[:-1].mean(0)-r[:-1])[:,None,:]
 c=c+torch.stack((shift[...,0].expand(-1,2),torch.zeros_like(c[...,0]),shift[...,1].expand(-1,2)),dim=-1)
 dz=torch.cat([d[:-1],d.new_zeros((1,2))])
 z=z+torch.stack((-dz[:,0],torch.zeros_like(dz[:,0]),-dz[:,1]),-1)[:,None]
 q=undo(z)
 q=q.clone();q[:,m.ANKLE]=c-m.ALPHA*v;q[:,m.TOE]=c+(1-m.ALPHA)*v
 q2=q.clone();q2[:,m.KNEE]=q[:,m.KNEE]+m.K*q[:,m.ANKLE]
 h=undo(y[:,3:4])
 rr=r[:-1];off=torch.stack((rr[:,0],torch.zeros_like(rr[:,0]),rr[:,1]),-1)
 q2=q2+off[:,None]
 root=torch.stack((rr[:,0],h[:,0],rr[:,1]),-1)
 return torch.cat([root[:,None],q2],dim=1)

def world_native(x):
 n=len(x)
 a=torch.cat([x.new_zeros(1),2*x[:-1,0].cumsum(0)])
 c=torch.cos(a);sn=torch.sin(a)
 d=torch.stack((c[1:]*x[:-1,1]-sn[1:]*x[:-1,2],sn[1:]*x[:-1,1]+c[1:]*x[:-1,2]),-1)
 r=torch.cat([x.new_zeros((1,2)),d.cumsum(0)],0)
 q=x[:,4:].reshape(n,21,3)
 joints=torch.stack((c[:,None]*q[...,0]-sn[:,None]*q[...,2]+r[:,None,0],q[...,1],sn[:,None]*q[...,0]+c[:,None]*q[...,2]+r[:,None,1]),-1)
 root=torch.stack((r[:,0],x[:,3],r[:,1]),-1)
 return torch.cat([root[:,None],joints],1)

def support(w):
 v=w[:,panel.TOE]-w[:,panel.ANK]
 rr=torch.sqrt(v[...,0]**2+v[...,2]**2+1e-16)
 up=torch.stack((-v[...,0]*v[...,1]/rr,rr,-v[...,2]*v[...,1]/rr),dim=-1)
 co=torch.as_tensor(panel.COEFF,device=w.device,dtype=w.dtype)
 return w[:,panel.ANK]+co[:,0,None]*v+co[:,1,None]*up

def run(arm,step,device,out):
 ck=torch.load(arm_dir(arm)/f'ae_step{step:05d}.pt',map_location='cpu',weights_only=False)
 ae=AE_models['AE_Model'](input_width=67).to(device);ae.load_state_dict(ck['model']);ae.eval().double().requires_grad_(False)
 norm=stats(arm); rows=[]
 name,records=next(panels())
 for mid,raw in records[:4]:
  ref=panel.ric(raw.astype('float64'));p=panel.support(ref);_,mask,_,_,_=panel.refdata(ref)
  edges=panel.mask_plant(p)
  if not edges.any(): continue
  x=normalized(raw,arm,*norm,device)
  with torch.no_grad(): z=ae.encoder(x.double().permute(0,2,1)).detach().requires_grad_(True)
  def decode(z):
   y=unnormalize(ae.decode(z),arm,*norm)
   if arm=='motion67':return world67(y[0].double())
   if arm=='cawd':return cawd_to_world_joints(y.double())[0]
   return world_native(y[0])
  w=decode(z)
  if arm=='motion67':
   yn=unnormalize(ae.decode(z),arm,*norm)[0].detach().cpu().numpy()
   err=np.max(abs(w.detach().cpu().numpy()-m.decode(yn,world=True)))
   if err>2e-5: raise ValueError(f'world parity {err}')
  em=torch.as_tensor(edges,device=device)
  def objective(z,kind):
   w=decode(z);p=support(w)[...,[0,2]]
   if kind=='speed':return ((p[1:]-p[:-1])[em]**2).mean()*400
   # Endpoint displacement over the fixed 11-frame planted windows.
   pp=p.unfold(0,11,1).permute(0,1,3,2)
   mm=torch.as_tensor(mask,device=device)
   return ((pp[:,:,-1]-pp[:,:,0])[mm]**2).mean()
  base=w.detach().cpu().numpy()
  for kind in ['speed','endpoint']:
   for ratio in [1.,.5,.25]:
    rng=np.random.default_rng(3407);tokens=z.shape[-1]
    chosen=np.zeros(tokens,bool);chosen[rng.permutation(tokens)[:max(1,round(tokens*ratio))]]=True
    allowed=torch.tensor(chosen,device=device)[None,None,:]
    zz=z.detach().clone().requires_grad_(True)
    initial=float(objective(zz,kind).detach()); target=initial*.9**2
    if initial<1e-14:
     rows.append(dict(motion_id=mid,kind=kind,mask=ratio,status='near_zero'));continue
    f=objective(zz,kind);g=torch.autograd.grad(f,zz)[0]*allowed
    direction=-g/(g.norm()+1e-20)
    eps=1e-4
    fd=(float(objective(zz.detach()+eps*direction,kind))-float(objective(zz.detach()-eps*direction,kind)))/(2*eps)
    analytic=float((g*direction).sum())
    # Backtrack each step and bisect the last step to reach the same 10% RMS target.
    cur=zz.detach();val=initial
    for it in range(12):
     if val<=target:break
     cur=cur.detach().requires_grad_(True);f=objective(cur,kind)
     grad=torch.autograd.grad(f,cur)[0]*allowed
     d=-grad/(grad.norm()+1e-20)
     lo=0.;hi=1.
     for _ in range(24):
      if float(objective(cur.detach()+hi*d,kind))<val:break
      hi*=.5
     trial=cur.detach()+hi*d;v=float(objective(trial,kind))
     if v>=val:break
     if v<=target:
      for _ in range(12):
       alpha=(lo+hi)/2;vv=float(objective(cur.detach()+alpha*d,kind))
       if vv>target:lo=alpha
       else:hi=alpha
      trial=cur.detach()+hi*d;v=float(objective(trial,kind))
     cur=trial;val=v
    pred=decode(cur.detach()).detach().cpu().numpy()
    before=panel.score(base,ref);after=panel.score(pred,ref)
    def movement(w):
     v=np.diff(w,axis=0)*20
     swing=panel.refdata(ref)[-1]
     sv=np.linalg.norm(np.diff(panel.support(w)[...,[0,2]],axis=0),axis=-1)*20
     return dict(root_travel_m=np.linalg.norm(v[:,0][:,[0,2]],axis=-1).sum()/20,
                 body_speed_m_s=np.linalg.norm(v,axis=-1).mean(),
                 upper_speed_m_s=np.linalg.norm(v[:,12:22],axis=-1).mean(),
                 swing_speed_m_s=sv[swing].mean() if swing.any() else np.nan)
    row=dict(motion_id=mid,kind=kind,mask=ratio,status='reached' if val<=target*1.001 else 'unattained',initial=initial,final=val,analytic=analytic,finite_difference=fd)
    for k in ['stick','drift','drift_err','jitter_err','speed','rootchange','viswing','bchange','bone']:
     row[k+'_before']=before.get(k);row[k+'_after']=after.get(k)
    for key,value in movement(base).items():row[key+'_before']=value
    for key,value in movement(pred).items():row[key+'_after']=value
    row['bone_change_cm']=panel.rms(panel.bones(pred)-panel.bones(base))*100
    rows.append(row)
 path=Path(out)
 with path.open('x') as f:json.dump(rows,f,indent=2,allow_nan=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--step',type=int,default=10000);p.add_argument('--device',default='cuda:0');p.add_argument('--out',required=True);a=p.parse_args()
 if Path(a.out).exists():
  print('Existing probe retained:',a.out,flush=True);sys.exit(0)
 torch.set_num_threads(1);run(a.arm,a.step,a.device,a.out)
