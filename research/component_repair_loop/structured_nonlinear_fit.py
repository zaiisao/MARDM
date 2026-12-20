"""Test a fixed nonlinear feature expansion for the grounded-event readout."""
from common import *
from native_oracle_distill_expanded import predict
from native_oracle_horizontal_contract import decode,root_contract,observe_y
from native_absolute_event_fit import height_features
from physical_target_projected import decoder
from physical_direct import NON
from physical_native import bone_error
from bone_contract import project
from diagnostics.motion_metrics import event_error
import argparse
from structured_nonlinear_features import expand

@torch.no_grad()
def load_train(d,ae):
 files=sorted((STORE/'structured_posterior_train').glob('*.pt'));assert len(files)==64
 p=[torch.load(f,map_location='cpu',weights_only=True) for f in files]
 z={k:torch.cat([v[k] for v in p]).to(d) for k in ('x','f','states','geometry','length')}
 z['ids']=[i for v in p for i in v['ids']]
 assert len(set(z['ids']))==256
 z['m']=torch.tensor(np.load(DATA/'Mean.npy'),device=d).float()
 z['sd']=torch.tensor(np.load(DATA/'Std.npy'),device=d).float()
 hs=[]
 for i in range(0,256,4):
  sl=slice(i,i+4);y=decode(ae,z['x'][sl],z['length'][sl])
  low,*_=observe_y(y,z['length'][sl],z['states'][sl],z['geometry'][sl],z['m'],z['sd'])
  hs.append(height_features(low[:,None],z['states'][sl,None],z['length'][sl])[:,0])
 z['hf']=torch.cat(hs)
 return z

def fit():
 torch.set_num_threads(2);d=device();ae=decoder().to(d);z=load_train(d,ae)
 init=torch.load(STORE/'structured_margin_fit.pt',map_location=d,weights_only=True)
 base=torch.cat((z['hf'],z['f'],z['x']),-1)
 init['base_mu']=init['mu'].clone();init['base_sd']=init['sd'].clone()
 gen=torch.Generator(device=d).manual_seed(2026124603)
 init['projection']=torch.randn(base.shape[-1],128,device=d,generator=gen)/base.shape[-1]**.5
 allf=expand(base,init)
 init['mu']=torch.cat((init['mu'],torch.zeros(128,device=d)))
 init['sd']=torch.cat((init['sd'],torch.ones(128,device=d)))
 oldw=init['w']
 w=torch.cat((oldw[:-1],torch.zeros(128,oldw.shape[-1],device=d),oldw[-1:]),0).requires_grad_(True)
 def aug(v):
  return torch.cat(((v-init['mu'])/init['sd'],torch.ones(*v.shape[:-1],1,device=d)),-1)
 valid=torch.arange(49,device=d)[None]<z['length'][:,None]//4
 aa=aug(allf[valid]).double()
 chol=torch.linalg.cholesky(aa.T@aa/len(aa)+.01*torch.eye(aa.shape[-1],device=d,dtype=aa.dtype))
 rng=np.random.default_rng(2026124502);dual=torch.zeros(6,device=d);history=[]
 for it in range(800):
  ix=rng.choice(256,2,replace=False)
  x=z['x'][ix];st=z['states'][ix];l=z['length'][ix];g=z['geometry'][ix];m,sd=z['m'],z['sd']
  af=aug(allf[ix]);mask=valid[ix];fr=torch.arange(196,device=d)[None,None,:]<l[:,None,None]
  with torch.no_grad():
   y0=decode(ae,x,l);lo0,j0,b0,s0,t0,sw0,p0=observe_y(y0,l,st,g,m,sd)
   target=torch.where(st!=0,torch.zeros_like(lo0),lo0.clamp_min(0))
   # Only interior airborne frames receive the proxy margin. Keep the original
   # target near transitions, where an unloaded foot can be close to the floor.
   interior=torch.zeros_like(st,dtype=torch.bool)
   interior[:,:,2:-2]=(st[:,:,:-4]==0)&(st[:,:,1:-3]==0)&(st[:,:,2:-2]==0)&(st[:,:,3:-1]==0)&(st[:,:,4:]==0)
   target=torch.where(interior,lo0.clamp_min(.05),target)
  def objective(ww):
   delta=af@ww
   delta=delta*(init['bound']/delta.norm(dim=-1,keepdim=True).clamp_min(init['bound']))*mask[...,None]
   yy=project(root_contract(decode(ae,x+delta,l),y0),y0,m,sd)
   lo,j,b,s,tr,sw,pen=observe_y(yy,l,st,g,m,sd)
   def rms(v):
    fm=fr[:,0]
    while fm.ndim<v.ndim:fm=fm.unsqueeze(-1)
    return (v.square()*fm).sum(tuple(range(1,v.ndim)))/fm.expand_as(v).sum(tuple(range(1,v.ndim))).clamp_min(1)+1e-12
   height=(torch.nn.functional.smooth_l1_loss(lo/.04,target/.04,reduction='none')*fr).sum((1,2))/fr.expand_as(lo).sum((1,2))
   df=fr[...,1:]&fr[...,:-1]
   temporal=(((torch.diff(lo,dim=-1)-torch.diff(target,dim=-1))/.04).square()*df).sum((1,2))/df.expand_as(lo[...,:-1]).sum((1,2)).clamp_min(1)
   root=rms(j[:,:,0:1]-j0[:,:,0:1]).sqrt();non=rms(j[:,:,NON]-j0[:,:,NON]).sqrt()
   v=torch.stack((root/.005-1,non/.005-1,(s/s0.clamp_min(1e-3)-1)/.05,
    (pen-p0)/.01-1,(.9*t0-tr)/t0.clamp_min(.01),(.9*sw0-sw)/sw0.clamp_min(.01)),1)
   pos=v.clamp_min(0)
   # Directly optimize the failed fixed-plan speed metric in physical units.
   # Fixed 4 cm event-proxy boundary with a 1 cm margin on each side.
   event_violation=torch.where(st!=0,(lo.abs()-.03).clamp_min(0),(.05-lo).clamp_min(0))/.04
   event_loss=(event_violation.square()*fr).sum((1,2))/fr.expand_as(lo).sum((1,2))
   return (height+.25*temporal+s/.1+event_loss).mean()+(pos.square()+dual*pos).mean(0).sum(),v,height
  loss,v,height=objective(w);grad,=torch.autograd.grad(loss,w)
  if not torch.isfinite(grad).all():raise RuntimeError('nonfinite gradient')
  with torch.no_grad():
   direction=torch.cholesky_solve(grad.double(),chol)
   step=(direction*grad.double()).sum().clamp_min(1e-24).sqrt()
   direction=(direction*(.003/step)).float();scale=1.;accepted=False
   for _ in range(6):
    cand=w-scale*direction;new,_,_=objective(cand)
    if torch.isfinite(new) and new<=loss.detach():w.copy_(cand);accepted=True;break
    scale*=.5
   if accepted:dual=(dual+.02*v.detach().mean(0)).clamp(0,50)
  if it==0 or (it+1)%50==0:
   row=dict(step=it+1,loss=float(loss),height=float(height.mean()),gradient=float(grad.norm()),
    accepted=accepted,scale=scale,violations=v.detach().mean(0).tolist())
   history.append(row);print(row,flush=True)
 path=STORE/'structured_nonlinear_fit.pt';torch.save(dict(init,w=w.detach().cpu()),path)
 dump(HERE/'results/structured_nonlinear_fit.json',dict(sources=256,steps=800,history=history,sha256=sha(path),
  scope='Training-only fixed nonlinear feature expansion of the event-margin readout.'))

if __name__=='__main__':fit()
