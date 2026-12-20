"""Test progressively larger shared fits to feasible per-plan latent edits."""
from common import *
from native_absolute_event_fit import prepare
from native_joint_event_ladder import observe
from physical_target_projected import decoder
from physical_direct import NON
from diagnostics.motion_metrics import event_error

def ridge(x,y,p):
 # Standardize using the fitting cases only. One fixed ridge coefficient.
 mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-4)
 a=(x-mu)/sd
 a=torch.cat((a,torch.ones(len(a),1,device=a.device)),1).double()
 y=y.double()
 if len(a)<a.shape[1]:
  w=a.T@torch.linalg.solve(a@a.T+.01*torch.eye(len(a),device=a.device,dtype=a.dtype),y)
 else:
  w=torch.linalg.solve(a.T@a+.01*torch.eye(a.shape[1],device=a.device,dtype=a.dtype),a.T@y)
 return mu,sd,w.float(),p

def predict(f,fit):
 mu,sd,w,p=fit
 a=(f-mu)/sd;a=torch.cat((a,torch.ones(*a.shape[:-1],1,device=a.device)),dim=-1)
 return a@w

@torch.no_grad()
def main():
 torch.set_num_threads(2);d=device();ae=decoder().to(d);z=prepare('train',d,ae)
 oracle=torch.load(STORE/'native_joint_event_ladder_edits_n4_v2.pt',map_location=d,weights_only=True)
 p=torch.load(STORE/'physical_root_projector.pt',map_location=d,weights_only=True)
 # Only 4 sources were optimized. The targets already include the root projection.
 # Do not project again: the regularized projector is not idempotent. Edit order is plan-major.
 ids=oracle['ids'];plans=oracle['plans'];features=[];targets=[];meta=[]
 for edit,cid,k in zip(oracle['edits'],ids,plans):
  i=z['ids'].index(cid);k=int(k);n=int(z['length'][i]//4)
  f=torch.cat((z['hf'][i,k,:n],z['f'][i,k,:n],z['x'][i,k,:n]),-1)
  features.append(f);targets.append(edit[0,:n].to(d));meta.append((i,k,n))
 def fit(ix):
  return ridge(torch.cat([features[i] for i in ix]),torch.cat([targets[i] for i in ix]),p)
 def evaluate(ix,model):
  rows=[]
  for q in ix:
   i,k,n=meta[q];x=z['x'][i:i+1,k];l=z['length'][i:i+1];st=z['states'][i:i+1,k]
   g=z['geometry'][i:i+1];h=z['target'][i,k,:,:n*4];m,sd=z['m'],z['sd']
   delta=torch.zeros_like(x);delta[0,:n]=predict(features[q],model)
   lo0,j0,b0,s0,t0,sw0,p0=observe(ae,x,l,st,g,m,sd)
   lo,j,b,s,t,sw,pen=observe(ae,x+delta,l,st,g,m,sd)
   def rms(v):return float(v.square().mean().sqrt())
   ev=event_error((st[0,:,:n*4]!=0).cpu().numpy(),(lo[0,:,:n*4].abs()<=.04).cpu().numpy())
   rows.append(dict(id=z['ids'][i],plan=k,latent_rms=rms(delta[0,:n]-targets[q]),event_f1=ev[1],
    event_error_s=ev[0],speed_ratio=float(s[0]/s0[0].clamp_min(1e-6)),
    root_rms=rms(j[:,:,0:1]-j0[:,:,0:1]),non_rms=rms(j[:,:,NON]-j0[:,:,NON]),
    bone_rms=rms(b-b0),travel_ratio=float(t[0]/t0[0].clamp_min(.01)),
    swing_ratio=float(sw[0]/sw0[0].clamp_min(.01)),penetration_increase=float((pen-p0)[0])))
  return rows
 stages={}
 for name,ix in [('one_plan',[0]),('one_source',[q for q,(i,k,n) in enumerate(meta) if i==meta[0][0]]),
                 ('four_sources',list(range(len(meta))))]:
  model=fit(ix);stages[name]=evaluate(ix,model)
 loo=[]
 for src in sorted(set(i for i,k,n in meta)):
  tr=[q for q,(i,k,n) in enumerate(meta) if i!=src];te=[q for q,(i,k,n) in enumerate(meta) if i==src]
  loo.extend(evaluate(te,fit(tr)))
 out=dict(stages=stages,leave_one_source_out=loo,
  scope='Four training sources only. In-sample fits and exploratory leave-one-source-out. Targets are nonunique offline latent edits. No inference promotion.')
 dump(HERE/'results/native_oracle_distill_single_projection_v2.json',out);print(json.dumps({k:len(v) for k,v in stages.items()}),flush=True)
if __name__=='__main__':main()
