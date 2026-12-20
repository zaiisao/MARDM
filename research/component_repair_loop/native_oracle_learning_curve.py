"""Diagnose source transfer of the fixed ridge readout at three training sizes."""
from common import *
from native_absolute_event_fit import prepare
from native_oracle_distill_expanded import feat,predict
from native_joint_event_ladder import observe
from physical_target_projected import decoder
from physical_direct import NON
from diagnostics.motion_metrics import event_error

@torch.no_grad()
def main():
 torch.set_num_threads(2);d=device();ae=decoder().to(d);z=prepare('train',d,ae)
 oracle=torch.load(STORE/'native_joint_event_ladder_edits_n32_v2.pt',map_location=d,weights_only=True)
 cases=read(HERE/'results/native_joint_event_ladder_n32_v2.json')['cases']
 rows=[]
 for edit,cid,k,case in zip(oracle['edits'],oracle['ids'],oracle['plans'],cases):
  if not case['feasible'] or case['event_f1']<.5 or case['event_error_s']>.1:continue
  i=z['ids'].index(cid);n=int(z['length'][i]//4)
  rows.append((i,k,feat(z,i,k,n),edit[0,:n]))
 out={}
 for size in (8,16,24):
  selected=[r for r in rows if r[0]<size]
  x=torch.cat([r[2] for r in selected]);y=torch.cat([r[3] for r in selected])
  mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-4)
  a=torch.cat(((x-mu)/sd,torch.ones(len(x),1,device=d)),1).double()
  w=torch.linalg.solve(a.T@a+torch.eye(a.shape[1],device=d,dtype=a.dtype),a.T@y.double()).float()
  model=dict(mu=mu,sd=sd,w=w,bound=read(HERE/'results/native_joint_event_ladder_n32_v2.json')['bound'])
  scores=[]
  for i in range(24,32):
   n=int(z['length'][i]//4);l=z['length'][i:i+1];g=z['geometry'][i:i+1]
   vals=[]
   for k in range(4):
    x=z['x'][i:i+1,k];st=z['states'][i:i+1,k];delta=torch.zeros_like(x)
    delta[0,:n]=predict(feat(z,i,k,n),model)
    low0,j0,b0,s0,t0,sw0,p0=observe(ae,x,l,st,g,z['m'],z['sd'])
    low,j,b,s,t,sw,pen=observe(ae,x+delta,l,st,g,z['m'],z['sd'])
    ev=event_error((st[0,:,:n*4]!=0).cpu().numpy(),(low[0,:,:n*4].abs()<=.04).cpu().numpy())
    fr=torch.arange(196,device=d)<l[0]
    def rms(v):return float(v[0,fr].square().mean().sqrt())
    vals.append(dict(f1=ev[1],error=ev[0],speed_ratio=float(s/s0.clamp_min(1e-6)),
     root=rms(j[:,:,0:1]-j0[:,:,0:1]),non=rms(j[:,:,NON]-j0[:,:,NON]),bone=rms(b-b0),
     penetration=float(pen-p0)))
   scores.append(dict(id=z['ids'][i],**{k:float(np.mean([v[k] for v in vals])) for k in vals[0]}))
  out[str(size)]=dict(stats={k:ci([v[k] for v in scores]) for k in scores[0] if k!='id'},cases=scores)
 dump(HERE/'results/native_oracle_learning_curve.json',dict(curve=out,
  scope='Nested 8/16/24 training-source ridge fits, common held-out final 8 training sources. Diagnostic only, no independent confirmation.'))
 print(json.dumps({k:v['stats'] for k,v in out.items()}),flush=True)
if __name__=='__main__':main()
