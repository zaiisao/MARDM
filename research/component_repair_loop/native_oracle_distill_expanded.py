"""Fit one shared readout to the expanded feasible-edit targets."""
from common import *
from native_absolute_event_fit import prepare
from native_joint_event_ladder import observe
from native_oracle_distill import ridge
from physical_target_projected import decoder
from physical_direct import NON
from diagnostics.motion_metrics import event_error
import argparse

def feat(z,i,k,n):
 return torch.cat((z['hf'][i,k,:n],z['f'][i,k,:n],z['x'][i,k,:n]),-1)

def fit():
 torch.set_num_threads(2);d=device();ae=decoder().to(d);z=prepare('train',d,ae)
 oracle=torch.load(STORE/'native_joint_event_ladder_edits_n32_v2.pt',map_location=d,weights_only=True)
 xx=[];yy=[]
 cases=json.loads((HERE/'results/native_joint_event_ladder_n32_v2.json').read_text())['cases']
 for edit,cid,k,case in zip(oracle['edits'],oracle['ids'],oracle['plans'],cases):
  if not case['feasible'] or case['event_f1']<.5 or case['event_error_s']>.1:continue
  i=z['ids'].index(cid);n=int(z['length'][i]//4)
  xx.append(feat(z,i,k,n));yy.append(edit[0,:n])
 assert len(yy)>=64,'Fewer than 64 feasible targets'
 x=torch.cat(xx);y=torch.cat(yy)
 mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-4)
 a=torch.cat(((x-mu)/sd,torch.ones(len(x),1,device=d)),1).double();yd=y.double()
 # Fixed unit ridge on standardized features. Targets already contain the root projection.
 w=torch.linalg.solve(a.T@a+torch.eye(a.shape[1],device=d,dtype=a.dtype),a.T@yd).float()
 bound=json.loads((HERE/'results/native_joint_event_ladder_n32_v2.json').read_text())['bound']
 path=STORE/'native_oracle_distilled_expanded_v2.pt'
 torch.save(dict(mu=mu.cpu(),sd=sd.cpu(),w=w.cpu(),bound=bound),path)
 dump(HERE/'results/native_oracle_distill_expanded_fit_v2.json',dict(sources=32,plans=len(yy),tokens=len(x),
  ridge=1.,bound=bound,sha256=sha(path),scope='Projected latent targets from offline training-only oracles.'))
 print('fit',len(x),flush=True)

def predict(f,model):
 a=(f-model['mu'])/model['sd']
 a=torch.cat((a,torch.ones(*a.shape[:-1],1,device=a.device)),dim=-1)
 delta=a@model['w']
 return delta*(model['bound']/delta.norm(dim=-1,keepdim=True).clamp_min(model['bound']))

@torch.no_grad()
def evaluate(split):
 torch.set_num_threads(2);d=device();ae=decoder().to(d);z=prepare(split,d,ae)
 model=torch.load(STORE/'native_oracle_distilled_expanded_v2.pt',map_location=d,weights_only=True)
 records=[]
 for i in range(len(z['x'])):
  n=int(z['length'][i]//4);l=z['length'][i:i+1];g=z['geometry'][i:i+1]
  plans=[]
  for k in range(4):
   x=z['x'][i:i+1,k];st=z['states'][i:i+1,k];delta=torch.zeros_like(x)
   delta[0,:n]=predict(feat(z,i,k,n),model)
   lo0,j0,b0,s0,t0,sw0,p0=observe(ae,x,l,st,g,z['m'],z['sd'])
   lo,j,b,s,t,sw,pen=observe(ae,x+delta,l,st,g,z['m'],z['sd'])
   def rms(v):return float(v.square().mean().sqrt())
   ev=event_error((st[0,:,:n*4]!=0).cpu().numpy(),(lo[0,:,:n*4].abs()<=.04).cpu().numpy())
   plans.append(dict(event_f1=ev[1],event_error=ev[0],speed_ratio=float(s[0]/s0[0].clamp_min(1e-6)),
    root=rms(j[:,:,0:1]-j0[:,:,0:1]),non=rms(j[:,:,NON]-j0[:,:,NON]),bone=rms(b-b0),
    travel_margin=float((t-.9*t0)[0]),swing_margin=float((sw-.9*sw0)[0]),penetration=float((pen-p0)[0])))
  records.append(dict(id=z['ids'][i],plans=plans,**{k:float(np.mean([v[k] for v in plans])) for k in plans[0]}))
 keys=[k for k in records[0] if k not in ('id','plans')]
 stats={k:ci([r[k] for r in records]) for k in keys}
 ok=bool(stats['event_f1']['mean']>=.5 and stats['event_error']['mean']<=.1 and
  stats['speed_ratio']['mean']<=1.05 and stats['root']['mean']<=.005 and stats['non']['mean']<=.005 and
  stats['bone']['mean']<=.003 and stats['travel_margin']['mean']>=0 and stats['swing_margin']['mean']>=0 and
  stats['penetration']['ci95'][1]<=.01)
 out=dict(n=len(records),stats=stats,gate_pass=ok,scope='Source bootstrap of four constructive plans per source, cached native outputs.')
 dump(STORE/f'native_oracle_distill_expanded_{split}_cases.json',records)
 dump(HERE/f'results/native_oracle_distill_expanded_{split}_v2.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','calibration','development']);a=p.parse_args()
 fit() if a.stage=='fit' else evaluate(a.stage)
