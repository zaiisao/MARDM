"""Decompose the frame factor on the independently loaded sensor panel."""
from common import *
from sensor_calibration import UP
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions,foot_frame,flat_ankle_to_toe_angle
import argparse

@torch.inference_mode()
def main(split):
 sys.path.insert(0,str(UP));import anim,data
 d=device();post=baseline.models(d,generator=False)
 manifest=read(STORE/f'sensor_{split}_manifest.json');cache=np.load(STORE/f'sensor_{split}.npz')
 paths={s:{p.stem:p for p in data.Subject.from_id(s).preprocessed_files()} for s in {r['subject'] for r in manifest}}
 rows=[];parity=[]
 for i in range(0,len(manifest),4):
  rr=manifest[i:i+4];aa=[];tt=[]
  for r in rr:
   path=paths[r['subject']][r['sequence']];assert sha(path)==r['sha256']
   item=torch.load(path,map_location='cpu',weights_only=False);sl=slice(r['start']*5,(r['start']+40)*5,5)
   xyz=anim.FK(item['angles'][sl],item['skeleton'],item['trajectory'][sl],data.TOPOLOGY)
   xyz=torch.stack((-xyz[...,1],xyz[...,2],xyz[...,0]),-1).to(d)
   j=torch.zeros(1,40,22,3,device=d)
   j[0,:,7]=xyz[:,21];j[0,:,10]=xyz[:,22];j[0,:,8]=xyz[:,17];j[0,:,11]=xyz[:,18]
   a,t,_=feet_from_world_joints(j);aa.append(a.reshape(2,40,3));tt.append(t.reshape(2,40,3))
  a=torch.cat(aa);t=torch.cat(tt);n=len(a);length=torch.full((n,),40,device=d)
  side=torch.arange(2,device=d).repeat(len(rr));g,_=post.geometry_encoder(a,t,length,side)
  pts=support_point_positions(a,t,g);_,_,_,pitch=foot_frame(a,t)
  ids=torch.tensor([1,1,1,1,1,2,2],device=d);height=pts[...,1][:,:,ids]
  sc=post.scales();states=torch.arange(7,device=d)
  from torch.distributions import Normal
  h=torch.where((states==0)[None,None],Normal(sc['air_height_mean'],sc['air_height_sd']).log_prob(height),
   Normal(0.,sc['contact_height_sd']).log_prob(height))
  flat=(states==1)|(states==2)
  pf=Normal(flat_ankle_to_toe_angle(g)[:,None,None],sc['flat_pitch_sd']).log_prob(pitch)
  po=Normal(sc['other_pitch_mean'],sc['other_pitch_sd']).log_prob(pitch)
  pp=torch.where(flat[None,None],pf.expand(-1,-1,7),po)
  frame=h+pp
  parity.append(float((frame.cpu().reshape(len(rr),2,40,7)-torch.tensor(cache['frame'][i:i+len(rr)])).abs().max()))
  best=frame[...,1:].argmax(-1)+1
  def take(v):return v.gather(-1,best[...,None]).squeeze(-1)-v[...,0]
  dh=take(h);dp=take(pp);hy=height.gather(-1,best[...,None]).squeeze(-1)
  truth=torch.tensor(cache['truth'][i:i+len(rr)],device=d).reshape(-1,40).bool()
  vals={'height_margin':dh,'pitch_margin':dp,'best_contact_height_m':hy,'air_height_m':height[...,0],
   'pitch_rad':pitch[...,0],'height_dominates':(dh.abs()>dp.abs()).float()}
  for q,r in enumerate(rr):
   ix=slice(2*q,2*q+2);y=truth[ix];v={}
   for name,value in vals.items():
    z=value[ix]
    for label,mask in [('loaded',y),('unloaded',~y)]:
     v[name+'_'+label]=float(z[mask].mean()) if mask.any() else None
   rows.append(dict(subject=r['subject'],sequence=r['sequence'],values=v))
 groups={}
 for r in rows:groups.setdefault((r['subject'],r['sequence']),[]).append(r['values'])
 stats={k:ci([np.mean([v[k] for v in vs if v[k] is not None]) for vs in groups.values()
  if any(v[k] is not None for v in vs)]) for k in rows[0]['values']}
 out=dict(split=split,sequences=len(groups),max_frame_cache_error=max(parity),stats=stats,
  scope='Height and pitch contributions to best non-air state minus air frame score, with independent loading labels. Effective P3 geometry, not anatomical truth.')
 dump(STORE/f'contact_loading_factor_{split}_cases.json',rows);dump(HERE/f'results/contact_loading_factor_{split}.json',out)
 print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','confirmation']);main(p.parse_args().split)
