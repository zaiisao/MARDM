"""Test a per-window ground reference without changing the physical likelihood."""
from common import *
from sensor_calibration import UP
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.chain import chain_marginals
from sensor_calibration import scores
from torch.distributions import Normal
import argparse

@torch.inference_mode()
def main(split):
 sys.path.insert(0,str(UP));import anim,data
 d=device();post=baseline.models(d,generator=False)
 manifest=read(STORE/f'sensor_{split}_manifest.json');cache=np.load(STORE/f'sensor_{split}.npz')
 paths={s:{p.stem:p for p in data.Subject.from_id(s).preprocessed_files()} for s in {r['subject'] for r in manifest}}
 rows=[];sc=post.scales()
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
  pts=support_point_positions(a,t,g);ids=torch.tensor([1,1,1,1,1,2,2],device=d)
  h=pts[...,1][:,:,ids];state=torch.arange(7,device=d)
  frame=torch.tensor(cache['frame'][i:i+len(rr)],device=d).reshape(n,40,7)
  edge=torch.tensor(cache['prior'][i:i+len(rr)]+cache['velocity'][i:i+len(rr)],device=d).reshape(n,39,7,7)
  init=torch.tensor(cache['init'][i:i+len(rr)],device=d).reshape(n,7)
  truth=torch.tensor(cache['truth'][i:i+len(rr)],device=d).reshape(n,40).bool()
  old=torch.where((state==0)[None,None],Normal(sc['air_height_mean'],sc['air_height_sd']).log_prob(h),
   Normal(0.,sc['contact_height_sd']).log_prob(h))
  floor=h[...,1:].amin(-1).reshape(len(rr),80)
  offset=torch.quantile(floor,.05,dim=-1).repeat_interleave(2)
  oracle=[]
  for k in range(len(rr)):
   mask=truth[2*k:2*k+2];v=h[2*k:2*k+2,...,1:].amin(-1)
   oracle.append(v[mask].median() if mask.any() else offset[2*k])
  oracle=torch.stack(oracle).repeat_interleave(2)
  vals={}
  for name,off in [('original',torch.zeros(n,device=d)),('window_q05',offset),('label_oracle',oracle)]:
   hh=h-off[:,None,None]
   new=torch.where((state==0)[None,None],Normal(sc['air_height_mean'],sc['air_height_sd']).log_prob(hh),
    Normal(0.,sc['contact_height_sd']).log_prob(hh))
   gamma,_=chain_marginals(init,frame-old+new,edge,length)
   pred=gamma[...,1:].sum(-1).clamp(1e-6,1-1e-6)
   vals[name]=pred.reshape(len(rr),2,40).cpu().numpy()
  y=truth.reshape(len(rr),2,40).cpu().numpy()
  for k,r in enumerate(rr):
   rows.append(dict(subject=r['subject'],sequence=r['sequence'],offset=float(offset[2*k]),
    oracle_offset=float(oracle[2*k]),metrics={name:scores(v[k],y[k]) for name,v in vals.items()}))
 groups={}
 for r in rows:groups.setdefault((r['subject'],r['sequence']),[]).append(r)
 keys=('f1','brier','log_loss')
 levels={name:{k:ci([np.mean([r['metrics'][name][k] for r in rs]) for rs in groups.values()]) for k in keys}
  for name in ('original','window_q05','label_oracle')}
 paired={name:{k:ci([np.mean([r['metrics'][name][k]-r['metrics']['original'][k] for r in rs])
  for rs in groups.values()]) for k in keys} for name in ('window_q05','label_oracle')}
 out=dict(split=split,sequences=len(groups),levels=levels,paired=paired,
  scope='Constant per-window ground shift only. Q05 uses lowest support across both feet without labels. Label oracle is diagnostic only. Existing velocity and prior factors unchanged.')
 out['gate_pass']=bool(paired['window_q05']['brier']['ci95'][1]<0 and paired['window_q05']['log_loss']['ci95'][1]<0
  and paired['window_q05']['f1']['ci95'][0]>=-.02)
 dump(STORE/f'contact_ground_reference_{split}_cases.json',rows)
 dump(HERE/f'results/contact_ground_reference_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','confirmation']);main(p.parse_args().split)
