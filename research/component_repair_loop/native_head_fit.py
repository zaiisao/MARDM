"""Fit a bounded linear residual to the native denoiser's final hidden state."""
from common import *
from native_oracle_scale import load_z
from native_absolute_event_fit import prepare
from native_joint_event_ladder import observe
from physical_target_projected import decoder
from physical_direct import NON
from diagnostics.motion_metrics import event_error
import argparse

def load_h(split,device):
 files=sorted((STORE/f'native_head_capture_{split}').glob('*.pt'))
 expected={'train':32,'calibration':4,'development':6}[split]
 assert len(files)==expected,(split,len(files))
 parts=[torch.load(f,map_location='cpu',weights_only=True) for f in files]
 return torch.cat([p['h'] for p in parts]).to(device),[v for p in parts for v in p['ids']],max(max(p['parity']) for p in parts)

def predict(h,m):
 a=(h-m['mu'])/m['sd']
 a=torch.cat((a,torch.ones(*a.shape[:-1],1,device=a.device)),-1)
 delta=a@m['w']
 return delta*(m['bound']/delta.norm(dim=-1,keepdim=True).clamp_min(m['bound']))

@torch.no_grad()
def fit():
 torch.set_num_threads(2);d=device();z=load_z();h,ids,parity=load_h('train',d)
 assert ids==z['ids']
 old=torch.load(STORE/'native_joint_event_ladder_edits_n32_v2.pt',map_location=d,weights_only=True)
 cases=read(HERE/'results/native_joint_event_ladder_n32_v2.json')['cases']
 xx=[];yy=[]
 def add(i,k,edit,c):
  if not c['feasible'] or c['event_f1']<.5 or c['event_error_s']>.1:return
  n=int(z['length'][i]//4);xx.append(h[i,k,:n]);yy.append(edit[0,:n])
 for edit,cid,k,c in zip(old['edits'],old['ids'],old['plans'],cases):add(z['ids'].index(cid),k,edit,c)
 for i in range(32,128):
  part=torch.load(STORE/f'native_oracle_scale_edits/{i:04d}.pt',map_location=d,weights_only=True)
  for k,(edit,c) in enumerate(zip(part['edits'],part['cases'])):add(i,k,edit,c)
 x=torch.cat(xx);y=torch.cat(yy);mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-4)
 a=torch.cat(((x-mu)/sd,torch.ones(len(x),1,device=d)),1).double()
 w=torch.linalg.solve(a.T@a+torch.eye(a.shape[1],device=d,dtype=a.dtype),a.T@y.double()).float()
 bound=read(HERE/'results/native_joint_event_ladder_n32_v2.json')['bound']
 path=STORE/'native_head_fit.pt';torch.save(dict(mu=mu.cpu(),sd=sd.cpu(),w=w.cpu(),bound=bound),path)
 dump(HERE/'results/native_head_fit.json',dict(sources=128,plans=len(xx),tokens=len(x),width=x.shape[-1],
  ridge=1.,bound=bound,cache_parity=parity,sha256=sha(path),
  scope='Linear final-layer residual at native DDPM t=0, fitted on training oracle edits. No persistent base checkpoint modified.'))

@torch.no_grad()
def evaluate(split):
 torch.set_num_threads(2);d=device();ae=decoder().to(d);z=prepare(split,d,ae)
 h,ids,parity=load_h(split,d);assert ids==z['ids']
 model=torch.load(STORE/'native_head_fit.pt',map_location=d,weights_only=True);rows=[]
 for i,cid in enumerate(ids):
  n=int(z['length'][i]//4);l=z['length'][i:i+1];g=z['geometry'][i:i+1];vals=[]
  for k in range(4):
   x=z['x'][i:i+1,k];st=z['states'][i:i+1,k];delta=torch.zeros_like(x)
   delta[0,:n]=predict(h[i,k,:n],model)
   lo0,j0,b0,s0,t0,sw0,p0=observe(ae,x,l,st,g,z['m'],z['sd'])
   lo,j,b,s,t,sw,pen=observe(ae,x+delta,l,st,g,z['m'],z['sd'])
   def rms(v):return float(v.square().mean().sqrt())
   ev=event_error((st[0,:,:n*4]!=0).cpu().numpy(),(lo[0,:,:n*4].abs()<=.04).cpu().numpy())
   vals.append(dict(event_f1=ev[1],event_error=ev[0],speed_ratio=float(s/s0.clamp_min(1e-6)),
    root=rms(j[:,:,0:1]-j0[:,:,0:1]),non=rms(j[:,:,NON]-j0[:,:,NON]),bone=rms(b-b0),
    travel_margin=float(t-.9*t0),swing_margin=float(sw-.9*sw0),penetration=float(pen-p0)))
  rows.append(dict(id=cid,plans=vals,**{k:float(np.mean([v[k] for v in vals])) for k in vals[0]}))
 stats={k:ci([r[k] for r in rows]) for k in rows[0] if k not in ('id','plans')}
 ok=bool(stats['event_f1']['mean']>=.5 and stats['event_error']['mean']<=.1 and stats['speed_ratio']['mean']<=1.05 and
  stats['root']['mean']<=.005 and stats['non']['mean']<=.005 and stats['bone']['mean']<=.003 and
  stats['travel_margin']['mean']>=0 and stats['swing_margin']['mean']>=0 and stats['penetration']['ci95'][1]<=.01)
 out=dict(n=len(rows),stats=stats,cache_parity=parity,gate_pass=ok,
  scope='Frozen native-state head approximation on assembled latents. Does not include MAR feedback; native rollout required.')
 dump(STORE/f'native_head_{split}_cases.json',rows)
 dump(HERE/f'results/native_head_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','calibration','development']);a=p.parse_args()
 fit() if a.stage=='fit' else evaluate(a.stage)
