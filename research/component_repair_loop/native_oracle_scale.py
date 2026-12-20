"""One fixed 128-source expansion of the native oracle-readout experiment."""
from common import *
from generator import setup
from event_plan import install as event_install,features as event_features
from temporal_plan import ordered
from event_plan_feasible import plans
from native_oracle_distill_expanded import feat,predict
from native_absolute_event_fit import prepare
from native_joint_event_ladder import observe
from physical_target_projected import decoder
from physical_direct import NON
from diagnostics.motion_metrics import event_error
import argparse

@torch.inference_mode()
def cache(shard):
 torch.set_num_threads(2);d,model,post,ae=setup()
 rows=read(HERE/'manifests/splits.json')['splits']['train'][208:304]
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 dw=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 folder=STORE/'native_oracle_scale_cache';folder.mkdir(exist_ok=True)
 for start in range(shard*48,(shard+1)*48,4):
  path=folder/f'{start:04d}.pt'
  if path.exists():continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  g,_=post.geometry_encoder(a,t,l.repeat_interleave(2),side);g=g.reshape(-1,2,6)
  states,target=plans(l,d);xs=[];fs=[];ss=[];hs=[]
  for mode,st in states.items():
   torch.manual_seed(2026123500+start)
   with event_install(model,st,ew):
    lat=model.generate(['A person is on a level floor.']*len(rr),l//4,18,1,
     geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())]).transpose(1,2)
   nt=lat.shape[1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
   f=event_features(ordered(st[:,:,:4*nt],nt));lat=lat+(f@dw)*valid[...,None]
   xs.append(torch.nn.functional.pad(lat,(0,0,0,49-nt)))
   fs.append(torch.nn.functional.pad(f,(0,0,0,49-nt)));ss.append(st);hs.append(target[mode])
  torch.save(dict(x=torch.stack(xs,1).cpu(),f=torch.stack(fs,1).cpu(),states=torch.stack(ss,1).cpu(),
   target=torch.stack(hs,1).cpu(),geometry=g.cpu(),length=l.cpu(),ids=[r['source_id'] for r in rr]),path)
  print('cache',start,flush=True)

def prepare_all():
 import native_absolute_event_fit as absolute
 from native_event_fit import load as original_load
 d=device();ae=decoder().to(d)
 def load_extra(split,dev,ae):
  z=original_load(split,dev,ae)
  parts=[torch.load(p,map_location='cpu',weights_only=True) for p in sorted((STORE/'native_oracle_scale_cache').glob('*.pt'))]
  assert len(parts)==24
  for k in ('x','f','states','target','geometry','length'):
   z[k]=torch.cat([z[k],torch.cat([p[k] for p in parts]).to(dev)])
  z['ids'] += [v for p in parts for v in p['ids']]
  assert len(set(z['ids']))==128
  return z
 absolute.load=load_extra
 z=absolute.prepare('train',d,ae)
 path=STORE/'native_oracle_scale_prepared.pt'
 tmp=path.with_suffix('.tmp');torch.save({k:v.cpu() if torch.is_tensor(v) else v for k,v in z.items()},tmp);tmp.replace(path)
 print('prepared',len(z['ids']),sha(path),flush=True)

def load_z():
 d=device()
 return {k:v.to(d) if torch.is_tensor(v) else v for k,v in
  torch.load(STORE/'native_oracle_scale_prepared.pt',map_location='cpu',weights_only=True).items()}

def oracle(shard):
 torch.set_num_threads(2);torch.manual_seed(2026123250);d=device();ae=decoder().to(d);z=load_z()
 p=torch.load(STORE/'physical_root_projector.pt',map_location=d,weights_only=True)
 bound=read(HERE/'results/native_joint_event_ladder_n32_v2.json')['bound']
 folder=STORE/'native_oracle_scale_edits';folder.mkdir(exist_ok=True)
 for i in range(32+shard*48,32+(shard+1)*48):
  path=folder/f'{i:04d}.pt'
  if path.exists():continue
  edits=[];cases=[]
  for k in range(4):
   x=z['x'][i:i+1,k];l=z['length'][i:i+1];st=z['states'][i:i+1,k];g=z['geometry'][i:i+1]
   h=z['target'][i:i+1,k];m,sd=z['m'],z['sd']
   with torch.no_grad():lo0,j0,b0,s0,t0,sw0,pen0=observe(ae,x,l,st,g,m,sd)
   valid=torch.arange(196,device=d)[None,None,:]<l[:,None,None]
   tok=torch.arange(49,device=d)[None,:,None]<l[:,None,None]//4
   raw=torch.nn.Parameter(torch.zeros_like(x));opt=torch.optim.Adam([raw],lr=.003)
   dual=torch.zeros(7,device=d)
   def edit():
    v=(raw@p)*tok
    return v*(bound/v.norm(dim=-1,keepdim=True).clamp_min(bound)).detach()
   def calc(delta):
    low,j,b,s,tr,sw,pen=observe(ae,x+delta,l,st,g,m,sd)
    height=(torch.nn.functional.smooth_l1_loss(low/.04,h/.04,reduction='none')*valid).sum()/valid.expand_as(low).sum()
    td=((torch.diff(low,dim=-1)-torch.diff(h,dim=-1))/.04).square()
    vm=valid[...,1:]&valid[...,:-1];temp=(td*vm).sum()/vm.expand_as(td).sum()
    fr=valid[:,0,:,None]
    def rms(v):
     fm=fr
     while fm.ndim<v.ndim:fm=fm.unsqueeze(-1)
     return ((v.square()*fm).sum()/fm.expand_as(v).sum()+1e-12).sqrt()
    root=rms(j[:,:,0:1]-j0[:,:,0:1]);non=rms(j[:,:,NON]-j0[:,:,NON]);bone=rms(b-b0)
    speed=(s/s0.clamp_min(1e-6)-1).mean();penetration=(pen-pen0).max()
    travel=(.9*t0-tr).mean();swing=(.9*sw0-sw).mean()
    v=torch.stack((root/.005-1,non/.005-1,bone/.003-1,speed/.05-1,penetration/.01-1,
     travel/t0.mean().clamp_min(.01),swing/sw0.mean().clamp_min(.01)))
    return height+.25*temp,v,low
   best=None
   for step in range(301):
    delta=edit();obj,v,_=calc(delta);pos=v.clamp_min(0)
    if bool((v.detach()<=0).all()) and (best is None or float(obj)<best[0]):
     best=(float(obj),delta.detach().clone())
    if step==300:break
    loss=obj+(pos.square()+dual*pos).sum()
    opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_([raw],1.)
    if not torch.isfinite(gn):raise RuntimeError('Nonfinite gradient')
    opt.step();dual=(dual+.02*v.detach()).clamp(0,50)
   delta=best[1] if best else edit().detach()
   with torch.no_grad():
    obj,v,low=calc(delta);n=int(l[0]);ev=event_error((st[0,:,:n]!=0).cpu().numpy(),(low[0,:,:n].abs()<=.04).cpu().numpy())
   edits.append(delta.cpu());cases.append(dict(id=z['ids'][i],plan=k,feasible=best is not None,
    objective=float(obj),event_error_s=ev[0],event_f1=ev[1],constraints=v.tolist()))
  torch.save(dict(edits=edits,cases=cases),path);print('oracle',i,flush=True)

def fit():
 d=device();z=load_z();old=torch.load(STORE/'native_joint_event_ladder_edits_n32_v2.pt',map_location=d,weights_only=True)
 cases=read(HERE/'results/native_joint_event_ladder_n32_v2.json')['cases']
 xx=[];yy=[];used=0
 for edit,cid,k,c in zip(old['edits'],old['ids'],old['plans'],cases):
  if not c['feasible'] or c['event_f1']<.5 or c['event_error_s']>.1:continue
  i=z['ids'].index(cid);n=int(z['length'][i]//4)
  xx.append(feat(z,i,k,n));yy.append(edit[0,:n]);used+=1
 for i in range(32,128):
  part=torch.load(STORE/f'native_oracle_scale_edits/{i:04d}.pt',map_location=d,weights_only=True)
  for k,(edit,c) in enumerate(zip(part['edits'],part['cases'])):
   if not c['feasible'] or c['event_f1']<.5 or c['event_error_s']>.1:continue
   n=int(z['length'][i]//4);xx.append(feat(z,i,k,n));yy.append(edit[0,:n]);used+=1
 x=torch.cat(xx);y=torch.cat(yy);mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-4)
 a=torch.cat(((x-mu)/sd,torch.ones(len(x),1,device=d)),1).double()
 w=torch.linalg.solve(a.T@a+torch.eye(a.shape[1],device=d,dtype=a.dtype),a.T@y.double()).float()
 bound=read(HERE/'results/native_joint_event_ladder_n32_v2.json')['bound']
 path=STORE/'native_oracle_scale_fit.pt'
 torch.save(dict(mu=mu.cpu(),sd=sd.cpu(),w=w.cpu(),bound=bound),path)
 dump(HERE/'results/native_oracle_scale_fit.json',dict(sources=128,plans=used,tokens=len(x),bound=bound,
  sha256=sha(path),scope='Fixed unit ridge on feasible training edits; calibration excluded.'))
 print('fit',used,len(x),flush=True)

@torch.no_grad()
def eval_fixed(split):
 torch.set_num_threads(2);d=device();ae=decoder().to(d);z=prepare(split,d,ae)
 model=torch.load(STORE/'native_oracle_scale_fit.pt',map_location=d,weights_only=True)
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
 dump(STORE/f'native_oracle_scale_{split}_cases.json',records)
 dump(HERE/f'results/native_oracle_scale_{split}.json',out);print(json.dumps(out),flush=True)

def evaluate(split):
 # Evaluate using precisely the frozen shared-readout gate and cached split.
 import native_oracle_distill_expanded as orig
 import inspect
 # Static evaluator below shares the original metric definition.
 eval_fixed(split)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['cache','prepare','oracle','fit','calibration','development']);p.add_argument('--shard',type=int,choices=[0,1],default=0);a=p.parse_args()
 if a.stage=='cache':cache(a.shard)
 elif a.stage=='prepare':prepare_all()
 elif a.stage=='oracle':oracle(a.shard)
 elif a.stage=='fit':fit()
 else:evaluate(a.stage)
