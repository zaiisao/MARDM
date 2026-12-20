"""Compare existing feature contracts on a source-held-out training split."""
from common import *
from native_oracle_scale import load_z
from native_head_fit import load_h,predict
from native_oracle_distill_expanded import feat
from native_joint_event_ladder import observe
from physical_target_projected import decoder
from physical_direct import NON
from diagnostics.motion_metrics import event_error

@torch.no_grad()
def main():
 torch.set_num_threads(2);d=device();z=load_z();h,ids,_=load_h('train',d);assert ids==z['ids']
 old=torch.load(STORE/'native_joint_event_ladder_edits_n32_v2.pt',map_location=d,weights_only=True)
 cases=read(HERE/'results/native_joint_event_ladder_n32_v2.json')['cases']
 targets={}
 for e,cid,k,c in zip(old['edits'],old['ids'],old['plans'],cases):
  if c['feasible'] and c['event_f1']>=.5 and c['event_error_s']<=.1:targets[(ids.index(cid),k)]=e
 for i in range(32,128):
  part=torch.load(STORE/f'native_oracle_scale_edits/{i:04d}.pt',map_location=d,weights_only=True)
  for k,(e,c) in enumerate(zip(part['edits'],part['cases'])):
   if c['feasible'] and c['event_f1']>=.5 and c['event_error_s']<=.1:targets[(i,k)]=e
 def feature(i,k,n,kind):
  return h[i,k,:n] if kind=='head' else feat(z,i,k,n)
 models={}
 for kind in ('head','structured'):
  xx=[];yy=[]
  for (i,k),e in targets.items():
   if i>=96:continue
   n=int(z['length'][i]//4);xx.append(feature(i,k,n,kind));yy.append(e[0,:n])
  x=torch.cat(xx);y=torch.cat(yy);mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-4)
  a=torch.cat(((x-mu)/sd,torch.ones(len(x),1,device=d)),1).double()
  w=torch.linalg.solve(a.T@a+torch.eye(a.shape[1],device=d,dtype=a.dtype),a.T@y.double()).float()
  models[kind]=dict(mu=mu,sd=sd,w=w,bound=read(HERE/'results/native_joint_event_ladder_n32_v2.json')['bound'])
 ae=decoder().to(d);rows=[]
 for i in range(96,128):
  vals=[]
  for k in range(4):
   if (i,k) not in targets:continue
   n=int(z['length'][i]//4);l=z['length'][i:i+1];g=z['geometry'][i:i+1];st=z['states'][i:i+1,k]
   x=z['x'][i:i+1,k];oracle=targets[i,k][0,:n]
   lo0,j0,b0,s0,*_=observe(ae,x,l,st,g,z['m'],z['sd'])
   record={}
   for kind in models:
    delta=predict(feature(i,k,n,kind),models[kind]);full=torch.zeros_like(x);full[0,:n]=delta
    lo,j,b,s,*_=observe(ae,x+full,l,st,g,z['m'],z['sd'])
    ev=event_error((st[0,:,:4*n]!=0).cpu().numpy(),(lo[0,:,:4*n].abs()<=.04).cpu().numpy())
    record[kind]=dict(cosine=float(torch.nn.functional.cosine_similarity(delta.flatten(),oracle.flatten(),dim=0)),
     relative_mse=float((delta-oracle).square().sum()/oracle.square().sum().clamp_min(1e-8)),
     speed_ratio=float(s/s0.clamp_min(1e-6)),event_f1=ev[1],root=float((j[:,:,0]-j0[:,:,0]).square().mean().sqrt()),
     bone=float((b-b0).square().mean().sqrt()))
   vals.append(record)
  if vals:rows.append(dict(id=ids[i],plans=len(vals),**{kind:{m:float(np.mean([v[kind][m] for v in vals]))
   for m in vals[0][kind]} for kind in models}))
 stats={kind:{m:ci([r[kind][m] for r in rows]) for m in rows[0][kind]} for kind in models}
 out=dict(train_sources=96,heldout_sources=len(rows),heldout_plans=sum(r['plans'] for r in rows),stats=stats,
  paired={m:ci([r['head'][m]-r['structured'][m] for r in rows]) for m in rows[0]['head']},
  scope='Exploratory training-source split, fixed unit ridge, feasible nontrivial oracle targets. No candidate promotion.')
 dump(STORE/'oracle_feature_transfer_cases.json',rows);dump(HERE/'results/oracle_feature_transfer.json',out)
 print(json.dumps(out),flush=True)
if __name__=='__main__':main()
