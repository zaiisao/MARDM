"""Bounded absolute support-height readout on native constructive-plan outputs."""
from common import *
from native_event_fit import load,decode
from native_event_physical_features import features as physical_features
from physical_target_projected import decoder
from physical_direct import NON
import argparse

def height_features(low,states,length):
 # [B,plans,feet,frames] -> ordered four-frame features per latent token.
 b,k,feet,n=low.shape
 valid=torch.arange(n,device=low.device)[None,None,None,:]<length[:,None,None,None]
 h=low.clamp(-.2,.4)/.05
 contact=(states!=0).to(h.dtype)
 diff=torch.cat((torch.zeros_like(h[...,:1]),torch.diff(h,dim=-1)),dim=-1)
 f=torch.stack((h*contact,contact,diff),dim=-1)*valid[...,None]
 return f.reshape(b,k,feet,49,4,3).permute(0,1,3,2,4,5).reshape(b,k,49,24)

@torch.no_grad()
def prepare(split,d,ae):
 z=load(split,d,ae)
 ew=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 fw=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 z['x']=z['x']+z['f']@(ew+nw)
 xs=[];fs=[]
 for i in range(0,len(z['x']),2):
  x=z['x'][i:i+2];st=z['states'][i:i+2];l=z['length'][i:i+2];g=z['geometry'][i:i+2];b=len(x)
  xx=x.reshape(-1,49,512);ss=st.reshape(-1,2,196);ll=l.repeat_interleave(4);gg=g.repeat_interleave(4,0)
  pf=physical_features(ae,xx,ll,ss,gg,z['m'],z['sd'])
  xc=(xx+pf@fw).reshape_as(x)
  low=decode(ae,xc,l,st,g,z['m'],z['sd'])[0]
  xs.append(xc);fs.append(height_features(low,st,l))
 z['x']=torch.cat(xs);z['hf']=torch.cat(fs)
 return z

def terms(ae,z,w,ix):
 x,f,st,h,g,l=[z[k][ix] for k in ('x','hf','states','target','geometry','length')]
 m,sd=z['m'],z['sd'];valid=torch.arange(196,device=x.device)[None,None,None]<l[:,None,None,None]
 with torch.no_grad():low0,j0,b0,s0,tr0,sw0,pen0=decode(ae,x,l,st,g,m,sd)
 mask=torch.arange(49,device=x.device)[None,None,:]<l[:,None,None]//4
 low,j,b,s,tr,sw,pen=decode(ae,x+(f@w)*mask[...,None],l,st,g,m,sd)
 def masked(v):return (v*valid).sum()/valid.expand_as(v).sum().clamp_min(1)
 def rms(v):
  fr=valid[:,:,:, :,None] if False else torch.arange(196,device=x.device)[None,None,:]<l[:,None,None]
  while fr.ndim<v.ndim:fr=fr.unsqueeze(-1)
  vv=(v.square()*fr).sum()/fr.expand_as(v).sum().clamp_min(1)
  return (vv+1e-12).sqrt()
 height=masked(torch.nn.functional.smooth_l1_loss(low/.04,h/.04,reduction='none'))
 dvalid=valid[...,1:]&valid[...,:-1]
 derivative=((torch.diff(low,dim=-1)-torch.diff(h,dim=-1))/.04).square()
 temporal=(derivative*dvalid).sum()/dvalid.expand_as(derivative).sum().clamp_min(1)
 root=rms(j[:,:,:,0:1]-j0[:,:,:,0:1]);non=rms(j[:,:,:,NON]-j0[:,:,:,NON])
 bone=rms(b-b0);speed=(s-s0).mean();penetration=(pen-pen0).amax()
 travel=(tr-.9*tr0).mean();swing=(sw-.9*sw0).mean()
 viol=torch.stack((root/.005-1,non/.005-1,bone/.003-1,speed/.03-1,
  penetration/.01-1,-travel/tr0.mean().clamp_min(.01),-swing/sw0.mean().clamp_min(.01)))
 return height,temporal,viol,dict(root=root,non=non,bone=bone,speed=speed,penetration=penetration,travel=travel,swing=swing)

def fit(steps):
 torch.set_num_threads(2);torch.manual_seed(2026123210);d=device();ae=decoder().to(d)
 z=prepare('train',d,ae);p=torch.load(STORE/'physical_root_projector.pt',map_location=d,weights_only=True)
 raw=torch.nn.Parameter(torch.zeros(24,512,device=d));opt=torch.optim.Adam([raw],lr=.0003)
 dual=torch.zeros(7,device=d);rng=np.random.default_rng(2026123210);hist=[]
 for it in range(steps):
  ix=rng.choice(len(z['x']),2,replace=False)
  h,t,v,metrics=terms(ae,z,raw@p,ix);pos=v.clamp_min(0)
  loss=h+.25*t+(pos.square()+dual*pos).sum()
  opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_([raw],1.)
  if not torch.isfinite(gn):raise RuntimeError('Nonfinite gradient')
  opt.step();dual=(dual+.02*v.detach()).clamp(0,20)
  if it==0 or (it+1)%25==0:
   row=dict(step=it+1,height=float(h),temporal=float(t),gradient=float(gn),
    constraints={k:float(vv) for k,vv in metrics.items()})
   hist.append(row);print(row,flush=True)
 path=STORE/'native_absolute_event_fit.pt';torch.save(dict(w=(raw@p).detach().cpu()),path)
 dump(HERE/'results/native_absolute_event_fit.json',dict(steps=steps,history=hist,sha256=sha(path)))

@torch.no_grad()
def evaluate(split):
 d=device();ae=decoder().to(d);z=prepare(split,d,ae)
 w=torch.load(STORE/'native_absolute_event_fit.pt',map_location=d,weights_only=True)['w']
 from native_event_error_breakdown import count
 out={};stats=[]
 for i in range(0,len(z['x']),2):
  x,f,st,h,g,l=[z[k][i:i+2] for k in ('x','hf','states','target','geometry','length')]
  valid=torch.arange(49,device=d)[None,None,:]<l[:,None,None]//4
  pred=x+(f@w)*valid[...,None]
  low,_,_,s,tr,sw,pen=decode(ae,pred,l,st,g,z['m'],z['sd'])
  low0,_,_,s0,tr0,sw0,pen0=decode(ae,x,l,st,g,z['m'],z['sd'])
  from diagnostics.motion_metrics import event_error
  for j,n in enumerate(l.tolist()):
   vals=[]
   for k in range(4):
    ref=(st[j,k,:,:n]!=0).cpu().numpy()
    a=(low[j,k,:,:n].abs()<=.04).cpu().numpy();b=(low0[j,k,:,:n].abs()<=.04).cpu().numpy()
    ea,fa=event_error(ref,a);eb,fb=event_error(ref,b)
    vals.append((ea,fa,eb,fb))
   means=np.mean(vals,axis=0)
   stats.append(dict(event_error=float(means[0]),event_f1=float(means[1]),base_error=float(means[2]),
    base_f1=float(means[3]),speed_reduction=float((1-s[j]/s0[j].clamp_min(1e-6)).mean()),
    travel_margin=float((tr[j]-.9*tr0[j]).mean()),swing_margin=float((sw[j]-.9*sw0[j]).mean())))
 for k in stats[0]:out[k]=ci([r[k] for r in stats])
 out['gate_pass']=bool(out['event_f1']['mean']>=.5 and out['event_error']['mean']<=.1 and
  out['speed_reduction']['mean']>=-.05 and out['travel_margin']['mean']>=0 and out['swing_margin']['mean']>=0)
 out['scope']='Cached native constructive plans; native generation and independent confirmation required.'
 dump(HERE/f'results/native_absolute_event_{split}.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','calibration','development']);p.add_argument('--steps',type=int,default=250);a=p.parse_args()
 fit(a.steps) if a.stage=='fit' else evaluate(a.stage)
