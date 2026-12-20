"""Fit an event-local readout to decoded, coherent paired retiming contrasts."""
from common import *
from physical_target_projected import decoder
from physical_direct import NON,BONES
from temporal_plan import ordered
from event_plan import features
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions
from utils.motion_process import recover_from_ric
import argparse

def load(split,dev):
 z=dict(np.load(STORE/f'paired_local_{split}.npz'))
 out={k:torch.tensor(z[k],device=dev) for k in ('targets','mask','states','geometry','lengths')}
 out['ids']=z['indices']
 st=out['states'];out['f']=torch.stack([features(ordered(st[:,i],49)) for i in (0,1)],1)
 out['m']=torch.tensor(np.load(DATA/'Mean.npy'),device=dev).float()
 out['sd']=torch.tensor(np.load(DATA/'Std.npy'),device=dev).float()
 return out
def decode(ae,z,g,m,sd):
 y=ae.decode(z.transpose(1,2))
 if y.shape[-1]!=67:y=y.transpose(1,2)
 j=recover_from_ric(y*sd+m,22)
 a,t,_=feet_from_world_joints(j)
 b=len(j)
 pts=support_point_positions(a.reshape(-1,196,3),t.reshape(-1,196,3),
  g.reshape(-1,6)).reshape(b,2,196,3,3)
 low=pts[...,1].amin(-1)
 bi=BONES.to(z.device);bone=(j[:,:,bi[:,0]]-j[:,:,bi[:,1]]).norm(dim=-1)
 return low,j,bone
def terms(ae,d,w,ix):
 target=d['targets'][ix];g=d['geometry'][ix];l=d['lengths'][ix];f=d['f'][ix]
 base=target.mean(1);m=d['m'];sd=d['sd'];b=len(ix)
 with torch.no_grad():
  truth,_,_=decode(ae,target.reshape(-1,49,512),g.repeat_interleave(2,0),m,sd)
  truth=truth.reshape(b,2,2,196)
  low0,j0,b0=decode(ae,base,g,m,sd)
 pred,j,bone=decode(ae,(base[:,None]+f@w).reshape(-1,49,512),g.repeat_interleave(2,0),m,sd)
 pred=pred.reshape(b,2,2,196);j=j.reshape(b,2,196,22,3);bone=bone.reshape(b,2,196,-1)
 fr=torch.arange(196,device=l.device)[None]<l[:,None]
 # Restrict contrast scoring to the paired retiming span.
 span=d['mask'][ix].repeat_interleave(4,-1)&fr
 delta=truth[:,1]-truth[:,0];estimate=pred[:,1]-pred[:,0]
 denom=(span[:,None]*delta.square()).sum((1,2)).clamp_min(1e-7)
 ratio=((estimate-delta).square()*span[:,None]).sum((1,2))/denom
 align=(estimate*delta*span[:,None]).sum((1,2))/denom
 def rms(v):
  return (((v.square().mean(tuple(range(3,v.ndim)))*fr[:,None]).sum(-1)/l[:,None])+1e-12).sqrt().mean(1)
 root=rms(j[:,:,:,0:1]-j0[:,None,:,0:1])
 non=rms(j[:,:,:,NON]-j0[:,None,:,NON])
 bd=((bone-b0[:,None]).abs()*fr[:,None,:,None]).amax((1,2,3))
 return ratio,align,root,non,bd,denom
def fit(mode,steps):
 torch.set_num_threads(2);torch.manual_seed(20261232);dev=device();ae=decoder().to(dev);d=load('train',dev)
 # Starting at zero tests whether a feasible event direction can be learned.
 w=torch.nn.Parameter(torch.zeros(224,512,device=dev));opt=torch.optim.Adam([w],lr=.0001)
 dual=torch.zeros(3,device=dev);rng=np.random.default_rng(20261232);hist=[]
 for it in range(steps):
  ix=np.arange(4) if mode=='control' else rng.choice(len(d['targets']),4,replace=False)
  ratio,align,root,non,bd,_=terms(ae,d,w,ix)
  v=torch.stack((root/.005-1,non/.005-1,bd/.01-1),1)
  pos=v.clamp_min(0);loss=ratio.mean()+(pos.square().mean(0)+dual*pos.mean(0)).sum()
  opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_([w],1.)
  if not torch.isfinite(norm):raise RuntimeError('Nonfinite event gradient')
  opt.step();dual=(dual+.02*v.detach().mean(0)).clamp(0,20)
  if it==0 or (it+1)%25==0:
   rec=dict(step=it+1,ratio=float(ratio.mean()),root=float(root.mean()),gradient=float(norm))
   hist.append(rec);print(mode,rec,flush=True)
 dest=STORE/f'decoded_event_{mode}.pt';torch.save(dict(w=w.detach().cpu()),dest)
 dump(HERE/f'results/decoded_event_{mode}_train.json',dict(steps=steps,history=hist,sha256=sha(dest)))
@torch.no_grad()
def evaluate(mode):
 torch.set_num_threads(2);dev=device();ae=decoder().to(dev);d=load('development',dev)
 w=torch.load(STORE/f'decoded_event_{mode}.pt',map_location=dev,weights_only=True)['w']
 old=torch.load(STORE/'event_plan.pt',map_location=dev,weights_only=True)['w']
 vals=[]
 for i in range(0,len(d['targets']),4):
  ix=np.arange(i,min(i+4,len(d['targets'])))
  a=terms(ae,d,w,ix);b=terms(ae,d,old,ix)
  for k in range(len(ix)):
   vals.append(dict(ratio=float(a[0][k]),alignment=float(a[1][k]),root=float(a[2][k]),noncontact=float(a[3][k]),
    bone=float(a[4][k]),old_ratio=float(b[0][k]),target_energy=float(a[5][k])))
 out={k:ci([r[k] for r in vals]) for k in vals[0]}
 out['paired_ratio_change']=ci([r['ratio']-r['old_ratio'] for r in vals])
 out['relative_mse_gain']=1-out['ratio']['mean']/out['old_ratio']['mean']
 out['gate_pass']=bool(out['relative_mse_gain']>=.2 and out['paired_ratio_change']['ci95'][1]<0 and
  out['root']['mean']<=.005 and out['noncontact']['mean']<=.005 and out['bone']['mean']<=.01)
 out['scope']='Paired synthetic coherent retimings, decoded height contrasts. Existing event weights are applied as a terminal readout for this offline comparison.'
 dump(STORE/f'decoded_event_{mode}_development_cases.json',vals)
 dump(HERE/f'results/decoded_event_{mode}_development.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['control','fit','evaluate']);p.add_argument('--steps',type=int,default=300);p.add_argument('--mode',default='fit');a=p.parse_args()
 evaluate(a.mode) if a.stage=='evaluate' else fit(a.stage,a.steps)
