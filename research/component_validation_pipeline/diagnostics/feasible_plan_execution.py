"""Paired native execution of geometrically validated contact interventions."""
import sys,argparse
from pathlib import Path
from contextlib import nullcontext
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from cv_stats import ci
from physical import observations
from diagnostics.motion_metrics import metrics
from models.foot_contact.inference import recover_world_joints
from models.foot_contact.geometry import support_point_positions,flat_ankle_to_toe_angle

MODES=('stick','slide','hop_early','hop_late','left_hop')
CAPTION='A person is on a level floor.'
def plan(lengths,geometry,mode):
 b=len(lengths);T=196;device=geometry.device
 st=torch.ones(b,2,T,device=device,dtype=torch.long)
 heights=torch.zeros(b,2,T,device=device)
 early=torch.zeros(b,T,device=device,dtype=torch.bool);late=early.clone()
 for i,n in enumerate(lengths.tolist()):
  for mask,start in ((early,n//3),(late,2*n//3)):
   mask[i,start:start+7]=True
  if mode=='slide':st[i,:,:n]=2
  if mode in ('hop_early','hop_late','left_hop'):
   mask=late[i] if mode=='hop_late' else early[i]
   sides=[0] if mode=='left_hop' else [0,1]
   u=(torch.arange(7,device=device)+1)/8
   # Ballistic height between takeoff and landing, at 20 Hz.
   h=.5*9.81*(8/20)**2*u*(1-u)
   for side in sides:st[i,side,mask]=0;heights[i,side,mask]=h
  st[i,:,n:]=0
 return st,heights,early,late

def contract(l,g,mode):
 st,h,early,late=plan(l,g,mode);b=len(l);gg=g.reshape(b*2,6)
 angle=flat_ankle_to_toe_angle(gg).reshape(b,2)
 T=196;t=torch.arange(T,device=g.device)/20
 a=torch.zeros(b,2,T,3,device=g.device)
 if mode=='slide':a[...,0]=.30*t
 toe=a+.20*torch.stack((angle.cos(),angle.sin(),torch.zeros_like(angle)),-1)[:,:,None]
 p=support_point_positions(a.reshape(-1,T,3),toe.reshape(-1,T,3),gg).reshape(b,2,T,3,3)
 off=p[...,1].min(-1).values
 a[...,1]+=h-off;toe[...,1]+=h-off
 p=support_point_positions(a.reshape(-1,T,3),toe.reshape(-1,T,3),gg).reshape(b,2,T,3,3)
 low=p[...,1].min(-1).values
 valid=torch.arange(T,device=g.device)[None,None]<l[:,None,None]
 assert float((low-h)[valid.expand_as(low)].abs().max())<2e-6
 return st,h,early,late,dict(max_support_height_error=float((low-h)[valid.expand_as(low)].abs().max()),
  min_support_height=float(low[valid.expand_as(low)].min()),max_air_height=float(h.max()))
@torch.inference_mode()
def run(which,panel_name):
 device=seed_device();model,post,ae=models(device,which)
 n=24 if panel_name=='diagnostic' else 64
 z=dict(np.load(STORE/f'plans_{n}.npz'));rows=panel(n)
 used={r['source_id'] for r in panel(24)}
 ids=[i for i,r in enumerate(rows) if panel_name!='new40' or r['source_id'] not in used]
 sc=json.loads((STORE/f'scales_{n}.json').read_text());records=[];contracts=[]
 folder=STORE/f'feasible_execution_{panel_name}_{which}';folder.mkdir(exist_ok=True)
 modes=MODES if panel_name=='diagnostic' else ('stick','slide','hop_early','hop_late','left_hop')
 for start in range(0,len(ids),4):
  ix=ids[start:start+4];l=torch.tensor(z['lengths'][ix],device=device)
  g=torch.tensor(z['geometry'][ix],device=device);b=len(ix)
  for mode in modes:
   st,h,early,late,c=contract(l,g,mode)
   contracts.append(dict(batch=start,mode=mode,**c))
   seed(SEED+start);pri=torch.rand(b,int((l//4).max()),device=device)
   lat=model.generate([CAPTION]*b,l//4,18,1,geometry=g.reshape(b,12),
      contact_states=st[:,:,:4*int((l//4).max())],initial_priorities=pri)
   y=ae.decode_for_valid_lengths(lat,l//4)
   y=torch.nn.functional.pad(y,(0,0,0,196-y.shape[1])).cpu()
   lc=l.cpu();gc=g.cpu();stc=st.cpu()
   jj=recover_world_joints(y,lc,torch.tensor(z['mean']),torch.tensor(z['std']))
   vals,mov=observations(y,lc,torch.tensor(z['mean']),torch.tensor(z['std']),gc,stc,sc)
   met=metrics(y,lc,torch.tensor(z['mean']),torch.tensor(z['std']),gc,stc)
   a=jj[:,:,[7,8]].permute(0,2,1,3);toe=jj[:,:,[10,11]].permute(0,2,1,3)
   pts=support_point_positions(a.reshape(-1,196,3),toe.reshape(-1,196,3),gc.reshape(-1,6)).reshape(b,2,196,3,3)
   low=pts[...,1].min(-1).values
   speed=torch.diff(pts[:,:,:,1],dim=2)[...,[0,2]].norm(dim=-1)*20
   for k,i in enumerate(ix):
    ln=int(l[k]);el=early[k,:ln].cpu();la=late[k,:ln].cpu()
    def av(v):return float(v.mean()) if v.numel() else None
    records.append(dict(source=i,mode=mode,**mov[k],**met[k],
     pad_speed_cm_s=av(speed[k,:,:ln-1]*100),mean_low_height_m=av(low[k,:,:ln]),
     early_left_height=av(low[k,0,:ln][el]),early_right_height=av(low[k,1,:ln][el]),
     late_left_height=av(low[k,0,:ln][la]),late_right_height=av(low[k,1,:ln][la]),
     early_left_speed=av(speed[k,0,:ln-1][el[1:]]*100),
     early_right_speed=av(speed[k,1,:ln-1][el[1:]]*100)))
   # Store compact per-foot time series for independent timing analysis.
   np.savez_compressed(folder/f'{start:03d}_{mode}.npz',source=np.asarray(ix),
    height=low[:,:,:int(l.max())].numpy(),speed=speed[:,:,:int(l.max())-1].numpy(),
    states=stc[:,:,:int(l.max())].numpy())
  print(which,panel_name,start+b,'/',len(ids),flush=True)
 dump(folder/'cases.json',records);dump(folder/'contracts.json',contracts)
 summary={m:{k:ci([r[k] for r in records if r['mode']==m]) for k in records[0] if k not in ('source','mode')} for m in modes}
 effects={}
 for a,b in [('slide','stick'),('hop_early','hop_late'),('left_hop','hop_early')]:
  aa={r['source']:r for r in records if r['mode']==a};bb={r['source']:r for r in records if r['mode']==b}
  effects[a+' minus '+b]={k:ci([aa[i][k]-bb[i][k] for i in aa.keys()&bb.keys()
   if isinstance(aa[i].get(k),(float,int)) and isinstance(bb[i].get(k),(float,int))])
   for k in next(iter(aa.values())) if k not in ('source','mode')}
 dump(folder/'summary.json',dict(summary=summary,effects=effects,
  caveat='Matched neutral text, noise and geometry. Plans have constructive planar foot trajectories; whole-body feasibility is not independently validated. Sliding permits motion and does not require a particular speed.'))
 dump(folder/'complete.json',dict(model=which,panel=panel_name,sources=len(ids),caption=CAPTION,device=str(device)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',choices=['P0','J3'],required=True)
 p.add_argument('--panel',choices=['diagnostic','new40'],default='diagnostic')
 a=p.parse_args();run(a.model,a.panel)
