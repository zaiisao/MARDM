"""Simplify the joint event/speed feasibility test to individual plans."""
from common import *
from native_absolute_event_fit import prepare
from physical_target_projected import decoder
from physical_direct import NON,BONES
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,classify_contact_transitions
from utils.motion_process import recover_from_ric
from diagnostics.motion_metrics import event_error

def observe(ae,x,l,st,g,m,sd):
 y=ae.decode_for_valid_lengths(x.transpose(1,2),l//4)
 y=torch.nn.functional.pad(y,(0,0,0,196-y.shape[1]))*sd+m
 j=recover_from_ric(y,22);a,t,_=feet_from_world_joints(j)
 pts=support_point_positions(a.reshape(-1,196,3),t.reshape(-1,196,3),g.reshape(-1,6)).reshape(-1,2,196,3,3)
 low=pts[...,1].amin(-1)
 dest=support_indices(st[:,:,1:])[...,None,None].expand(-1,-1,-1,1,3)
 vel=(pts[:,:,1:].gather(3,dest)-pts[:,:,:-1].gather(3,dest)).squeeze(3)*20
 valid=torch.arange(195,device=x.device)[None,None,:]+1<l[:,None,None]
 stick=(classify_contact_transitions(st[:,:,:-1],st[:,:,1:])==0)&valid
 air=(st[:,:,:-1]==0)&(st[:,:,1:]==0)&valid
 def mean(v,mask):return (v*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
 speed=mean(vel[...,[0,2]].norm(dim=-1),stick);swing=mean(vel[...,[0,2]].norm(dim=-1),air)
 tr=((j[:,1:,0][:,:,[0,2]]-j[:,:-1,0][:,:,[0,2]]).norm(dim=-1)*valid[:,0]).sum(-1)
 bi=BONES.to(x.device);bone=(j[:,:,bi[:,0]]-j[:,:,bi[:,1]]).norm(dim=-1)
 pen=(torch.relu(-low)*(torch.arange(196,device=x.device)[None,None,:]<l[:,None,None])).amax((1,2))
 return low,j,bone,speed,tr,swing,pen

def main(nsource=4):
 torch.set_num_threads(2);torch.manual_seed(2026123250);d=device();ae=decoder().to(d)
 z=prepare('train',d,ae);p=torch.load(STORE/'physical_root_projector.pt',map_location=d,weights_only=True)
 w=torch.load(STORE/'native_absolute_event_fit_v2.pt',map_location=d,weights_only=True)['w']
 with torch.no_grad():
  norms=(z['hf'][:8]@w).norm(dim=-1)
  valid=torch.arange(49,device=d)[None,None,:]<z['length'][:8,None,None]//4
  bound=max(.1,2*float(torch.quantile(norms[valid.expand_as(norms)],.95)))
 out=[];edits=[]
 # Start with one plan per source, then test all four only after a feasible solution exists.
 for k in range(4):
  for i in range(nsource):
   x=z['x'][i:i+1,k];l=z['length'][i:i+1];st=z['states'][i:i+1,k];g=z['geometry'][i:i+1]
   h=z['target'][i:i+1,k];m,sd=z['m'],z['sd']
   with torch.no_grad():lo0,j0,b0,s0,t0,sw0,pen0=observe(ae,x,l,st,g,m,sd)
   valid=torch.arange(196,device=d)[None,None,:]<l[:,None,None]
   tok=torch.arange(49,device=d)[None,:,None]<l[:,None,None]//4
   fr=valid[:,0,:,None]
   raw=torch.nn.Parameter(torch.zeros_like(x));opt=torch.optim.Adam([raw],lr=.003)
   dual=torch.zeros(7,device=d)
   def edit():
    v=(raw@p)*tok
    return v*(bound/v.norm(dim=-1,keepdim=True).clamp_min(bound)).detach()
   def rms(v):
    mask=fr
    while mask.ndim<v.ndim:mask=mask.unsqueeze(-1)
    return ((v.square()*mask).sum()/mask.expand_as(v).sum().clamp_min(1)+1e-12).sqrt()
   def calc(delta):
    low,j,b,s,tr,sw,pen=observe(ae,x+delta,l,st,g,m,sd)
    height=(torch.nn.functional.smooth_l1_loss(low/.04,h/.04,reduction='none')*valid).sum()/valid.expand_as(low).sum()
    td=((torch.diff(low,dim=-1)-torch.diff(h,dim=-1))/.04).square()
    vm=valid[...,1:]&valid[...,:-1];temp=(td*vm).sum()/vm.expand_as(td).sum()
    root=rms(j[:,:,0:1]-j0[:,:,0:1]);non=rms(j[:,:,NON]-j0[:,:,NON]);bone=rms(b-b0)
    speed=(s/s0.clamp_min(1e-6)-1).mean();penetration=(pen-pen0).max()
    travel=(.9*t0-tr).mean();swing=(.9*sw0-sw).mean()
    v=torch.stack((root/.005-1,non/.005-1,bone/.003-1,speed/.05-1,penetration/.01-1,
     travel/t0.mean().clamp_min(.01),swing/sw0.mean().clamp_min(.01)))
    return height+.25*temp,v,(low,root,non,bone,speed,penetration,travel,swing)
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
    obj,v,vals=calc(delta);low=vals[0];n=int(l[0]);ev=event_error((st[0,:,:n]!=0).cpu().numpy(),(low[0,:,:n].abs()<=.04).cpu().numpy())
    row=dict(id=z['ids'][i],plan=k,feasible=best is not None,objective=float(obj),constraints=v.tolist(),
     event_error_s=ev[0],event_f1=ev[1],max_token_norm=float(delta.norm(dim=-1).max()))
    out.append(row);edits.append(delta.cpu());print(row,flush=True)
 result=dict(bound=bound,cases=out,feasible=sum(r['feasible'] for r in out),
  event_error=ci([r['event_error_s'] for r in out]),event_f1=ci([r['event_f1'] for r in out]),
  scope='Independent per-example offline optimization. Multiple plans share each training source; plan-level summaries are descriptive.')
 path=STORE/f'native_joint_event_ladder_edits_n{nsource}_v2.pt';torch.save(dict(edits=edits,ids=[r['id'] for r in out],plans=[r['plan'] for r in out]),path)
 result['edits_sha256']=sha(path)
 dump(HERE/f'results/native_joint_event_ladder_n{nsource}_v2.json',result)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--sources',type=int,default=4);main(parser.parse_args().sources)
