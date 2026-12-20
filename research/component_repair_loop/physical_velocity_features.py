"""Test a physically sufficient readout for constrained latent targets.

Features are measured from the native xstart decode, without gradients or
optimization at inference. This is an offline screening experiment.
"""
from common import *
from physical_target_temporal import data
from physical_target_projected import decoder,measure
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import classify_contact_transitions,support_indices
from utils.motion_process import recover_root_rot_pos,qrot,t2m_kinematic_chain
import argparse
NON=[1,2,3,6,9,12,13,14,15,16,17,18,19,20,21]
BONES=torch.tensor(sorted({tuple(sorted((a,b))) for ch in t2m_kinematic_chain for a,b in zip(ch[:-1],ch[1:])}))

@torch.no_grad()
def features(ae,x,lens,st,g,m,sd):
 y=ae.decode(x.permute(0,2,1))
 if y.shape[-1]!=67:y=y.permute(0,2,1)
 y=y*sd+m
 from utils.motion_process import recover_from_ric
 j=recover_from_ric(y,22);rot,_=recover_root_rot_pos(y)
 a,t,_=feet_from_world_joints(j)
 pts=support_point_positions(a.reshape(-1,196,3),t.reshape(-1,196,3),g.reshape(-1,6)).reshape(-1,2,196,3,3)
 dest=support_indices(st[:,:,1:])[...,None,None].expand(-1,-1,-1,1,3)
 vel=(pts[:,:,1:].gather(3,dest)-pts[:,:,:-1].gather(3,dest)).squeeze(3)*20
 vel=qrot(rot[:,:-1,None].transpose(1,2).expand(-1,2,-1,-1),vel)
 stick=(classify_contact_transitions(st[:,:,:-1],st[:,:,1:])==0)
 valid=torch.arange(195,device=x.device)[None,None,:]+1<lens[:,None,None]
 v=vel[...,[0,2]]*(stick&valid)[...,None]
 v=torch.nn.functional.pad(v,(0,0,0,1)).reshape(-1,2,49,4,2)
 return v.permute(0,2,3,1,4).reshape(-1,49,16)

def load(split):
 z,p,x,one,valid,mask=data(split)
 st=torch.tensor(z['states']).reshape(-1,2,196)
 g=torch.tensor(z['geometry']).repeat_interleave(2,0)
 lens=torch.tensor(z['lengths']).repeat_interleave(2)
 m=torch.tensor(np.load(DATA/'Mean.npy')).float();sd=torch.tensor(np.load(DATA/'Std.npy')).float()
 return z,x,mask,st,g,lens,m,sd

def feat_batches(ae,d):
 z,x,mask,st,g,lens,m,sd=d
 return torch.cat([features(ae,x[i:i+8],lens[i:i+8],st[i:i+8],g[i:i+8],m,sd)
  for i in range(0,len(x),8)])[mask]

@torch.no_grad()
def fit():
 torch.set_num_threads(2);ae=decoder();d=load('train')
 f=feat_batches(ae,d).double()
 delta=torch.cat([torch.load(p,weights_only=True)['delta'] for p in sorted((STORE/'physical_target_chunks').glob('*.pt'))]).double()
 assert len(f)==len(delta)
 scale=f.square().mean(0).sqrt().clamp_min(1e-6);a=f/scale
 w=torch.linalg.solve(a.T@a+torch.eye(a.shape[1],dtype=a.dtype),a.T@delta)/scale[:,None]
 torch.save(dict(w=w.float()),STORE/'physical_velocity_features.pt')
 print('fit',len(f),sha(STORE/'physical_velocity_features.pt'),flush=True)

@torch.no_grad()
def evaluate(tag="",weight_tag=None):
 torch.set_num_threads(2);ae=decoder();d=load('development')
 z,x,mask,st,g,lens,m,sd=d
 w=torch.load(STORE/('physical_velocity_features'+(tag if weight_tag is None else weight_tag)+'.pt'),weights_only=True)['w']
 delta=feat_batches(ae,d)@w;candidate=x.clone();candidate[mask]+=delta;rows=[]
 for i in range(0,len(x),4):
  sl=slice(i,i+4)
  a,j,tr,sw,has,_=measure(ae,x[sl],lens[sl],st[sl],g[sl],m,sd)
  b,jj,tt,ww,_,_=measure(ae,candidate[sl],lens[sl],st[sl],g[sl],m,sd)
  valid=torch.arange(196)[None]<lens[sl,None]
  def rms(v):return ((v.square().mean(tuple(range(2,v.ndim)))*valid).sum(-1)/lens[sl]).sqrt()
  b0=(j[:,:,BONES[:,0]]-j[:,:,BONES[:,1]]).norm(dim=-1)
  b1=(jj[:,:,BONES[:,0]]-jj[:,:,BONES[:,1]]).norm(dim=-1)
  bone=((b1-b0).abs()*valid[...,None]).amax((1,2))
  for v in range(len(a)):
   if has[v]:rows.append(dict(source=(i+v)//2,ratio=float(b[v].sqrt()/a[v].sqrt().clamp_min(1e-9)),
    root_margin=float(tt[v]-.9*tr[v]),swing_margin=float(ww[v]-.9*sw[v]),bone_max=float(bone[v]),
    root_rmse=float(rms(jj[:,:,0:1]-j[:,:,0:1])[v]),noncontact_rmse=float(rms(jj[:,:,NON]-j[:,:,NON])[v])))
 by={i:[r for r in rows if r['source']==i] for i in sorted({r['source'] for r in rows})}
 def agg(k,fn=lambda x:x):return ci([np.mean([fn(r[k]) for r in rr]) for rr in by.values()])
 out=dict(speed_reduction=agg('ratio',lambda x:1-x),root_margin=agg('root_margin'),swing_margin=agg('swing_margin'),
  root_rmse=agg('root_rmse'),noncontact_rmse=agg('noncontact_rmse'),bone_max=agg('bone_max'),
  scope='Held-out t49 offline physical-feature readout; no native generation claim.')
 out['gate_pass']=bool(out['speed_reduction']['mean']>=.1 and out['speed_reduction']['ci95'][0]>0 and
  out['root_margin']['mean']>=0 and out['swing_margin']['mean']>=0 and out['root_rmse']['mean']<=.005 and out['noncontact_rmse']['mean']<=.005 and out['bone_max']['mean']<=.01)
 dump(STORE/('physical_velocity_features'+tag+'_dev_cases.json'),rows)
 dump(HERE/('results/physical_velocity_features'+tag+'.json'),out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','evaluate']);a=p.parse_args()
 fit() if a.stage=='fit' else evaluate()
