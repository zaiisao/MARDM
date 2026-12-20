"""Fit the horizontal-root-preserving output contract on training sources."""
from common import *
from native_oracle_scale import load_z
from native_oracle_distill_expanded import predict,feat
from native_absolute_event_fit import prepare
from diagnostics.motion_metrics import event_error
from native_oracle_horizontal_contract import decode,root_contract,observe_y
from physical_target_projected import decoder
from physical_direct import NON
import argparse

def fit():
 torch.set_num_threads(2);torch.manual_seed(2026123700);d=device();ae=decoder().to(d);z=load_z()
 init=torch.load(STORE/'native_oracle_scale_fit.pt',map_location=d,weights_only=True)
 w=init['w'].clone().requires_grad_(True)
 def aug(f):
  a=(f-init['mu'])/init['sd']
  return torch.cat((a,torch.ones(*a.shape[:-1],1,device=d)),-1)
 allf=torch.cat((z['hf'],z['f'],z['x']),-1)
 valid=torch.arange(49,device=d)[None,None,:]<z['length'][:,None,None]//4
 aa=aug(allf[valid.expand_as(allf[...,0])]).double()
 chol=torch.linalg.cholesky(aa.T@aa/len(aa)+.01*torch.eye(aa.shape[-1],device=d,dtype=aa.dtype))
 rng=np.random.default_rng(2026123700);dual=torch.zeros(7,device=d);history=[]
 for it in range(800):
  ix=[(int(rng.integers(len(z['x']))),int(rng.integers(4))) for _ in range(2)]
  x=torch.stack([z['x'][i,k] for i,k in ix]);st=torch.stack([z['states'][i,k] for i,k in ix])
  h=torch.stack([z['target'][i,k] for i,k in ix]);l=torch.stack([z['length'][i] for i,k in ix])
  g=torch.stack([z['geometry'][i] for i,k in ix]);m,sd=z['m'],z['sd']
  f=aug(torch.stack([allf[i,k] for i,k in ix]))
  mask=torch.arange(49,device=d)[None]<l[:,None]//4
  fr=torch.arange(196,device=d)[None,None,:]<l[:,None,None]
  with torch.no_grad():
   y0=decode(ae,x,l);lo0,j0,b0,s0,t0,sw0,p0=observe_y(y0,l,st,g,m,sd)
  def objective(ww):
   delta=f@ww
   delta=delta*(init['bound']/delta.norm(dim=-1,keepdim=True).clamp_min(init['bound']))*mask[...,None]
   y=root_contract(decode(ae,x+delta,l),y0)
   low,j,b,s,t,sw,pen=observe_y(y,l,st,g,m,sd)
   def rms(v):
    fm=fr[:,0]
    while fm.ndim<v.ndim:fm=fm.unsqueeze(-1)
    return ((v.square()*fm).sum(tuple(range(1,v.ndim)))/fm.expand_as(v).sum(tuple(range(1,v.ndim))).clamp_min(1)+1e-12).sqrt()
   height=(torch.nn.functional.smooth_l1_loss(low/.04,h/.04,reduction='none')*fr).sum((1,2))/fr.expand_as(low).sum((1,2))
   df=fr[...,1:]&fr[...,:-1]
   temporal=(((torch.diff(low,dim=-1)-torch.diff(h,dim=-1))/.04).square()*df).sum((1,2))/df.expand_as(low[...,:-1]).sum((1,2))
   root=rms(j[:,:,0:1]-j0[:,:,0:1]);non=rms(j[:,:,NON]-j0[:,:,NON]);bone=rms(b-b0)
   v=torch.stack((root/.005-1,non/.005-1,bone/.003-1,(s/s0.clamp_min(1e-6)-1)/.05-1,
    (pen-p0)/.01-1,(.9*t0-t)/t0.clamp_min(.01),(.9*sw0-sw)/sw0.clamp_min(.01)),1)
   pos=v.clamp_min(0)
   return (height+.25*temporal).mean()+(pos.square()+dual*pos).mean(0).sum(),v,height
  loss,v,height=objective(w);grad,=torch.autograd.grad(loss,w)
  if not torch.isfinite(grad).all():raise RuntimeError('Nonfinite gradient')
  with torch.no_grad():
   direction=torch.cholesky_solve(grad.double(),chol).float()
   maxstep=(aa.float()@direction).norm(dim=-1).max().clamp_min(1e-12)
   direction=direction*(.02/maxstep);accepted=False;scale=1.
   for _ in range(6):
    candidate=w-scale*direction;newloss,_,_=objective(candidate)
    if torch.isfinite(newloss) and newloss<=loss.detach():
     w.copy_(candidate);accepted=True;break
    scale*=.5
   if accepted:dual=(dual+.02*v.detach().mean(0)).clamp(0,50)
  if it==0 or (it+1)%50==0:
   row=dict(step=it+1,loss=float(loss),height=float(height.mean()),gradient=float(grad.norm()),
    accepted=accepted,scale=scale,violations=v.detach().mean(0).tolist())
   history.append(row);print(row,flush=True)
 path=STORE/'native_oracle_horizontal_fit.pt';torch.save(dict(init,w=w.detach()),path)
 dump(HERE/'results/native_oracle_horizontal_fit.json',dict(steps=800,maximum_train_token_step=.02,
  history=history,sha256=sha(path),scope='Training-only decoded physical objective with fixed horizontal root channels.'))


@torch.no_grad()
def evaluate(split):
 torch.set_num_threads(2);d=device();ae=decoder().to(d);z=prepare(split,d,ae)
 model=torch.load(STORE/'native_oracle_horizontal_fit.pt',map_location=d,weights_only=True);records=[]
 for i in range(len(z['x'])):
  n=int(z['length'][i]//4);l=z['length'][i:i+1];g=z['geometry'][i:i+1];vals=[]
  for k in range(4):
   x=z['x'][i:i+1,k];st=z['states'][i:i+1,k];delta=torch.zeros_like(x)
   delta[0,:n]=predict(feat(z,i,k,n),model)
   y0=decode(ae,x,l);y=root_contract(decode(ae,x+delta,l),y0)
   lo0,j0,b0,s0,t0,sw0,p0=observe_y(y0,l,st,g,z['m'],z['sd'])
   lo,j,b,s,t,sw,pen=observe_y(y,l,st,g,z['m'],z['sd'])
   fr=torch.arange(196,device=d)<l[0]
   def rms(v):return float(v[0,fr].square().mean().sqrt())
   ev=event_error((st[0,:,:int(l[0])]!=0).cpu().numpy(),(lo[0,:,:int(l[0])].abs()<=.04).cpu().numpy())
   vals.append(dict(event_f1=ev[1],event_error=ev[0],speed_ratio=float(s/s0.clamp_min(1e-6)),
    root=rms(j[:,:,0:1]-j0[:,:,0:1]),non=rms(j[:,:,NON]-j0[:,:,NON]),bone=rms(b-b0),
    travel_margin=float(t-.9*t0),swing_margin=float(sw-.9*sw0),penetration=float(pen-p0)))
  records.append(dict(id=z['ids'][i],plans=vals,**{k:float(np.mean([v[k] for v in vals])) for k in vals[0]}))
 stats={k:ci([r[k] for r in records]) for k in records[0] if k not in ('id','plans')}
 ok=bool(stats['event_f1']['mean']>=.5 and stats['event_error']['mean']<=.1 and stats['speed_ratio']['mean']<=1.05 and
  stats['root']['mean']<=.005 and stats['non']['mean']<=.005 and stats['bone']['mean']<=.003 and
  stats['travel_margin']['mean']>=0 and stats['swing_margin']['mean']>=0 and stats['penetration']['ci95'][1]<=.01)
 dump(STORE/f'native_oracle_horizontal_fit_{split}_cases.json',records)
 out=dict(n=len(records),stats=stats,gate_pass=ok,scope='Decoded output intervention preserves the first three RIC root channels while retaining edited root height. This is not a latent-space or native-generation result.')
 dump(HERE/f'results/native_oracle_horizontal_fit_{split}.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','calibration','development']);a=p.parse_args()
 fit() if a.stage=='fit' else evaluate(a.stage)
