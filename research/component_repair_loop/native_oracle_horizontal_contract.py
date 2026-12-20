"""Test an exact decoded-root contract for the scaled oracle readout."""
from common import *
from native_absolute_event_fit import prepare
from native_oracle_distill_expanded import feat,predict
from physical_target_projected import decoder
from physical_direct import NON,BONES
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,classify_contact_transitions
from utils.motion_process import recover_from_ric
from diagnostics.motion_metrics import event_error
import argparse

def observe_y(y,l,st,g,m,sd):
 j=recover_from_ric(y*sd+m,22);a,t,_=feet_from_world_joints(j)
 pts=support_point_positions(a.reshape(-1,196,3),t.reshape(-1,196,3),g.reshape(-1,6)).reshape(-1,2,196,3,3)
 low=pts[...,1].amin(-1);dest=support_indices(st[:,:,1:])[...,None,None].expand(-1,-1,-1,1,3)
 vel=(pts[:,:,1:].gather(3,dest)-pts[:,:,:-1].gather(3,dest)).squeeze(3)*20
 valid=torch.arange(195,device=y.device)[None,None,:]+1<l[:,None,None]
 stick=(classify_contact_transitions(st[:,:,:-1],st[:,:,1:])==0)&valid
 air=(st[:,:,:-1]==0)&(st[:,:,1:]==0)&valid
 def mean(v,mask):return (v*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
 speed=mean(vel[...,[0,2]].norm(dim=-1),stick);swing=mean(vel[...,[0,2]].norm(dim=-1),air)
 travel=((j[:,1:,0][:,:,[0,2]]-j[:,:-1,0][:,:,[0,2]]).norm(dim=-1)*valid[:,0]).sum(-1)
 bi=BONES.to(y.device);bone=(j[:,:,bi[:,0]]-j[:,:,bi[:,1]]).norm(dim=-1)
 pen=(torch.relu(-low)*(torch.arange(196,device=y.device)[None,None,:]<l[:,None,None])).amax((1,2))
 return low,j,bone,speed,travel,swing,pen

def decode(ae,x,l):
 y=ae.decode_for_valid_lengths(x.transpose(1,2),l//4)
 return torch.nn.functional.pad(y,(0,0,0,196-y.shape[1]))

def root_contract(y,base):
 out=y.clone();out[...,:3]=base[...,:3];return out

@torch.no_grad()
def main(split):
 torch.set_num_threads(2);d=device();ae=decoder().to(d);z=prepare(split,d,ae)
 model=torch.load(STORE/'native_oracle_scale_fit.pt',map_location=d,weights_only=True);records=[]
 for i in range(len(z['x'])):
  n=int(z['length'][i]//4);l=z['length'][i:i+1];g=z['geometry'][i:i+1];vals=[]
  for k in range(4):
   x=z['x'][i:i+1,k];st=z['states'][i:i+1,k];delta=torch.zeros_like(x)
   delta[0,:n]=predict(feat(z,i,k,n),model)
   y0=decode(ae,x,l);y=root_contract(decode(ae,x+delta,l),y0)
   lo0,j0,b0,s0,t0,sw0,p0=observe_y(y0,l,st,g,z['m'],z['sd'])
   lo,j,b,s,t,sw,pen=observe_y(y,l,st,g,z['m'],z['sd'])
   fr=torch.arange(196,device=d)<l[0]
   def rms(v):return float(v[0,fr].square().mean().sqrt())
   ev=event_error((st[0,:,:int(l[0])]!=0).cpu().numpy(),(lo[0,:,:int(l[0])].abs()<=.04).cpu().numpy())
   vals.append(dict(event_f1=ev[1],event_error=ev[0],speed_ratio=float(s/s0.clamp_min(1e-6)),
    root=rms(j[:,:,0:1]-j0[:,:,0:1]),non=rms(j[:,:,NON]-j0[:,:,NON]),bone=rms(b-b0),
    travel_margin=float(t-.9*t0),swing_margin=float(sw-.9*sw0),penetration=float(pen-p0)))
  records.append(dict(id=z['ids'][i],plans=vals,**{k:float(np.mean([v[k] for v in vals])) for k in vals[0]}))
 stats={k:ci([r[k] for r in records]) for k in records[0] if k not in ('id','plans')}
 ok=bool(stats['event_f1']['mean']>=.5 and stats['event_error']['mean']<=.1 and stats['speed_ratio']['mean']<=1.05 and
  stats['root']['mean']<=.005 and stats['non']['mean']<=.005 and stats['bone']['mean']<=.003 and
  stats['travel_margin']['mean']>=0 and stats['swing_margin']['mean']>=0 and stats['penetration']['ci95'][1]<=.01)
 dump(STORE/f'native_oracle_horizontal_contract_{split}_cases.json',records)
 out=dict(n=len(records),stats=stats,gate_pass=ok,scope='Decoded output intervention preserves the first three RIC root channels while retaining edited root height. This is not a latent-space or native-generation result.')
 dump(HERE/f'results/native_oracle_horizontal_contract_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['calibration','development']);main(p.parse_args().split)
