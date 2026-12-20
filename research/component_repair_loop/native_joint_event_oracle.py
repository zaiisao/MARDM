"""Offline per-source latent feasibility probe for the event/speed tradeoff."""
from common import *
from native_absolute_event_fit import prepare
from native_event_fit import decode
from physical_target_projected import decoder
from physical_direct import NON
from diagnostics.motion_metrics import event_error

def main():
 torch.set_num_threads(2);torch.manual_seed(2026123220);d=device();ae=decoder().to(d)
 z=prepare('train',d,ae);p=torch.load(STORE/'physical_root_projector.pt',map_location=d,weights_only=True)
 w=torch.load(STORE/'native_absolute_event_fit_v2.pt',map_location=d,weights_only=True)['w']
 with torch.no_grad():
  norms=(z['hf'][:8]@w).norm(dim=-1)
  valid=torch.arange(49,device=d)[None,None,:]<z['length'][:8,None,None]//4
  bound=max(.1,2*float(torch.quantile(norms[valid.expand_as(norms)],.95)))
 results=[]
 for start in range(0,8,2):
  x,st,h,g,l=[z[k][start:start+2] for k in ('x','states','target','geometry','length')]
  m,sd=z['m'],z['sd'];b=len(x)
  valid=torch.arange(196,device=d)[None,None,None,:]<l[:,None,None,None]
  tok=torch.arange(49,device=d)[None,None,:,None]<l[:,None,None,None]//4
  fr=torch.arange(196,device=d)[None,None,:]<l[:,None,None]
  with torch.no_grad():lo0,j0,bo0,s0,tr0,sw0,pen0=decode(ae,x,l,st,g,m,sd)
  raw=torch.nn.Parameter(torch.zeros_like(x));opt=torch.optim.Adam([raw],lr=.02)
  dual=torch.zeros(7,device=d)
  def rms(v):
   mask=fr
   while mask.ndim<v.ndim:mask=mask.unsqueeze(-1)
   return ((v.square()*mask).sum()/mask.expand_as(v).sum().clamp_min(1)+1e-12).sqrt()
  def edit():
   v=(raw@p)*tok
   return v*(bound/v.norm(dim=-1,keepdim=True).clamp_min(bound)).detach()
  def objective(delta):
   low,j,bone,s,tr,sw,pen=decode(ae,x+delta,l,st,g,m,sd)
   height=(torch.nn.functional.smooth_l1_loss(low/.04,h/.04,reduction='none')*valid).sum()/valid.expand_as(low).sum()
   temporal=((torch.diff(low,dim=-1)-torch.diff(h,dim=-1))/.04).square()
   vm=valid[...,1:]&valid[...,:-1];temporal=(temporal*vm).sum()/vm.expand_as(temporal).sum()
   root=rms(j[:,:,:,0:1]-j0[:,:,:,0:1]);non=rms(j[:,:,:,NON]-j0[:,:,:,NON])
   br=rms(bone-bo0);speed=(s/s0.clamp_min(1e-6)-1).mean()
   pen=(pen-pen0).amax();travel=(.9*tr0-tr).mean();swing=(.9*sw0-sw).mean()
   v=torch.stack((root/.005-1,non/.005-1,br/.003-1,speed/.05-1,pen/.01-1,
    travel/tr0.mean().clamp_min(.01),swing/sw0.mean().clamp_min(.01)))
   return height,temporal,v,(low,root,non,br,speed,pen,travel,swing)
  for it in range(200):
   delta=edit();height,temporal,v,_=objective(delta);pos=v.clamp_min(0)
   loss=height+.25*temporal+(pos.square()+dual*pos).sum()
   opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_([raw],1.)
   if not torch.isfinite(gn):raise RuntimeError('Nonfinite oracle gradient')
   opt.step();dual=(dual+.03*v.detach()).clamp(0,30)
  with torch.no_grad():
   delta=edit();height,temporal,v,vals=objective(delta);low=vals[0]
   for i,n in enumerate(l.tolist()):
    ev=[event_error((st[i,k,:,:n]!=0).cpu().numpy(),(low[i,k,:,:n].abs()<=.04).cpu().numpy()) for k in range(4)]
    results.append(dict(id=z['ids'][start+i],event_error=float(np.mean([a for a,_ in ev])),
     event_f1=float(np.mean([a for _,a in ev]))))
   print(start,'height',float(height),'constraints',v.tolist(),'max_norm',float(delta.norm(dim=-1).max()),flush=True)
 out=dict(n=len(results),bound=bound,event_error=ci([r['event_error'] for r in results]),
  event_f1=ci([r['event_f1'] for r in results]),batch_constraints='See log; aggregated penalty constraints per batch.',
  scope='Per-example offline latent oracle, not a learned generator or exact feasibility proof.',cases=results)
 dump(HERE/'results/native_joint_event_oracle_v2.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
