"""Bounded isolated physical fitting on cached native predictions.

No production weights are updated. The opt-in head is fitted through the
frozen decoder with explicit motion-preservation constraints.
"""
from common import *
from physical_target_temporal import data
from physical_target_projected import decoder
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import classify_contact_transitions,support_indices
from utils.motion_process import recover_from_ric,t2m_kinematic_chain
import argparse
from torch import nn
NON=[1,2,3,6,9,12,13,14,15,16,17,18,19,20,21]
BONES=torch.tensor(sorted({tuple(sorted((a,b))) for ch in t2m_kinematic_chain for a,b in zip(ch[:-1],ch[1:])}))

class Head(nn.Module):
 def __init__(self):
  super().__init__()
  self.net=nn.Sequential(nn.Conv1d(512+56+12+2,96,5,padding=2),nn.SiLU(),
   nn.Conv1d(96,96,5,padding=4,dilation=2),nn.SiLU(),nn.Conv1d(96,512,1))
  nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x,plan,geom,valid,mask):
  z=torch.cat((x,plan,geom.flatten(1)[:,None].expand(-1,x.shape[1],-1)*20,
    valid[...,None],mask[...,None]),-1)
  return .02*self.net(z.transpose(1,2)).transpose(1,2)*mask[...,None]

def observe(ae,x,lens,st,g,m,sd):
 yy=ae.decode(x.permute(0,2,1))
 if yy.shape[-1]!=67:yy=yy.permute(0,2,1)
 j=recover_from_ric(yy*sd+m,22)
 a,t,_=feet_from_world_joints(j)
 pts=support_point_positions(a.reshape(-1,196,3),t.reshape(-1,196,3),g.reshape(-1,6)).reshape(-1,2,196,3,3)
 dest=support_indices(st[:,:,1:])[...,None,None].expand(-1,-1,-1,1,3)
 vel=(pts[:,:,1:].gather(3,dest)-pts[:,:,:-1].gather(3,dest)).squeeze(3)*20
 valid=torch.arange(195,device=x.device)[None,None,:]+1<lens[:,None,None]
 stick=(classify_contact_transitions(st[:,:,:-1],st[:,:,1:])==0)&valid
 air=(st[:,:,:-1]==0)&(st[:,:,1:]==0)&valid
 speed2=vel[...,[0,2]].square().sum(-1)
 def mean(v,mask):return (v*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
 root=j[:,:,0][:,:,[0,2]]
 travel=(torch.diff(root,dim=1).square().sum(-1).clamp_min(1e-12).sqrt()*(torch.arange(195,device=x.device)[None]<lens[:,None]-1)).sum(-1)
 swing=mean((speed2+1e-10).sqrt(),air)
 bi=BONES.to(x.device)
 bone=(j[:,:,bi[:,0]]-j[:,:,bi[:,1]]).norm(dim=-1)
 return mean(speed2,stick),j,travel,swing,stick.any((1,2)),bone

def load(split):
 z,p,x,one,valid,mask=data(split)
 st=torch.tensor(z['states']).reshape(-1,2,196)
 g=torch.tensor(z['geometry']).repeat_interleave(2,0)
 lens=torch.tensor(z['lengths']).repeat_interleave(2)
 m=torch.tensor(np.load(DATA/'Mean.npy')).float();sd=torch.tensor(np.load(DATA/'Std.npy')).float()
 return x,one,valid,mask,st,g,lens,m,sd

def terms(ae,head,d,idx):
 x,one,valid,mask,st,g,lens,m,sd=d
 x,one,valid,mask,st,g,lens=[v[idx] for v in (x,one,valid,mask,st,g,lens)]
 with torch.no_grad():
  s0,j0,tr0,sw0,has,b0=observe(ae,x,lens,st,g,m,sd)
 delta=head(x,one,g,valid,mask)
 s,j,tr,sw,_,bone=observe(ae,x+delta,lens,st,g,m,sd)
 fr=torch.arange(196)[None]<lens[:,None]
 def mse(v):return (v.square().mean(tuple(range(2,v.ndim)))*fr).sum(-1)/lens
 root=(mse(j[:,:,0:1]-j0[:,:,0:1])+1e-12).sqrt()
 non=(mse(j[:,:,NON]-j0[:,:,NON])+1e-12).sqrt()
 bd=((bone-b0).abs()*fr[...,None]).amax((1,2))
 violations=torch.stack((root/.005-1,non/.005-1,bd/.01-1,
  (.9*tr0-tr)/tr0.clamp_min(.01),(.9*sw0-sw)/sw0.clamp_min(.01)),1)
 ratio=s/s0.clamp_min(1e-6)
 return ratio,violations,has,root,non,bd,tr-.9*tr0,sw-.9*sw0

def train(mode,steps):
 torch.set_num_threads(2);torch.manual_seed(20261220)
 ae=decoder();d=load('train');head=Head();opt=torch.optim.Adam(head.parameters(),lr=.0005)
 rng=np.random.default_rng(20261220)
 # A fixed four-example positive control precedes the wider fit.
 fixed=np.array([i for i in range(len(d[0])) if d[3][i].any()][:4])
 dual=torch.zeros(5);history=[]
 for it in range(steps):
  idx=fixed if mode=='control' else rng.choice(len(d[0]),4,replace=False)
  ratio,v,has,*_=terms(ae,head,d,idx)
  loss=(ratio*has).sum()/has.sum().clamp_min(1)
  viol=v.clamp_min(0)
  loss=loss+(viol.square().mean(0)+dual*viol.mean(0)).sum()
  opt.zero_grad();loss.backward()
  norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
  if not torch.isfinite(norm):raise RuntimeError('nonfinite gradient')
  opt.step()
  dual=(dual+.02*v.detach().mean(0)).clamp(0,20)
  if (it+1)%25==0 or it==0:
   row=dict(step=it+1,ratio=float(ratio[has].mean()) if has.any() else None,
    violation=v.detach().mean(0).tolist(),gradient=float(norm))
   history.append(row);print(mode,row,flush=True)
 torch.save(head.state_dict(),STORE/f'physical_direct_{mode}.pt')
 dump(HERE/f'results/physical_direct_{mode}_train.json',dict(history=history,steps=steps,sha256=sha(STORE/f'physical_direct_{mode}.pt')))

@torch.no_grad()
def evaluate(mode,split):
 torch.set_num_threads(2);ae=decoder();head=Head()
 head.load_state_dict(torch.load(STORE/f'physical_direct_{mode}.pt',weights_only=True));head.eval()
 d=load(split);rows=[]
 for i in range(0,len(d[0]),4):
  idx=np.arange(i,min(i+4,len(d[0])))
  ratio,v,has,root,non,bd,tr,sw=terms(ae,head,d,idx)
  for k in range(len(idx)):
   if has[k]:rows.append(dict(source=int(idx[k]//2),ratio=float(ratio[k].clamp_min(0).sqrt()),
    root=float(root[k]),noncontact=float(non[k]),bone=float(bd[k]),travel_margin=float(tr[k]),swing_margin=float(sw[k])))
 by={i:[r for r in rows if r['source']==i] for i in sorted({r['source'] for r in rows})}
 def agg(k,fn=lambda x:x):return ci([np.mean([fn(r[k]) for r in rr]) for rr in by.values()])
 out=dict(speed_reduction=agg('ratio',lambda x:1-x),root_rmse=agg('root'),
  noncontact_rmse=agg('noncontact'),bone_max=agg('bone'),root_margin=agg('travel_margin'),swing_margin=agg('swing_margin'))
 out['gate_pass']=bool(out['speed_reduction']['mean']>=.1 and out['speed_reduction']['ci95'][0]>0
  and out['root_rmse']['mean']<=.005 and out['noncontact_rmse']['mean']<=.005
  and out['bone_max']['mean']<=.01 and out['root_margin']['mean']>=0 and out['swing_margin']['mean']>=0)
 out['scope']='Fixed native t49 predictions, paired source bootstrap. Native sampling not evaluated.'
 dump(STORE/f'physical_direct_{mode}_{split}_cases.json',rows)
 dump(HERE/f'results/physical_direct_{mode}_{split}.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('action',choices=['train','evaluate']);p.add_argument('mode',choices=['control','fit'])
 p.add_argument('--steps',type=int,default=50);p.add_argument('--split',default='development')
 a=p.parse_args()
 train(a.mode,a.steps) if a.action=='train' else evaluate(a.mode,a.split)
