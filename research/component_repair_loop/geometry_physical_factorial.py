"""Localize effective geometry's loading benefit to physical likelihood factors."""
from common import *
from sensor_calibration import UP,PROMPTS,scores
from contact_loading_readout import features
from diagnostics.components import text_encoder,encode
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions,foot_frame,flat_ankle_to_toe_angle
from torch.distributions import Normal
from scipy.special import expit
import itertools,argparse

@torch.inference_mode()
def main(split):
 sys.path.insert(0,str(UP));import anim,data
 d=device();post=baseline.models(d,generator=False);enc=post.geometry_encoder;clip=text_encoder(d);sc=post.scales()
 manifest=read(STORE/f'sensor_{split}_manifest.json');cached=dict(np.load(STORE/f'sensor_{split}.npz'))
 paths={s:{p.stem:p for p in data.Subject.from_id(s).preprocessed_files()} for s in {r['subject'] for r in manifest}}
 w=dict(np.load(STORE/'contact_loading_readout.npz'));out={};parity=[]
 def factors(a,t,g):
  b,T=a.shape[:2];pts=support_point_positions(a,t,g)
  ids=torch.tensor([1,1,1,1,1,2,2],device=d)
  heights=pts[...,1][:,:,ids];state=torch.arange(7,device=d)
  air=state==0;flat=(state==1)|(state==2)
  h=torch.where(air[None,None],Normal(sc['air_height_mean'],sc['air_height_sd']).log_prob(heights),
   Normal(0.,sc['contact_height_sd']).log_prob(heights))
  _,_,_,pitch=foot_frame(a,t)
  pf=Normal(flat_ankle_to_toe_angle(g)[:,None,None],sc['flat_pitch_sd']).log_prob(pitch)
  po=Normal(sc['other_pitch_mean'],sc['other_pitch_sd']).log_prob(pitch)
  p=torch.where(flat[None,None],pf.expand(-1,-1,7),po.expand(-1,-1,7))
  _,v=post.compatibility(a,t,g,torch.full((b,),T,device=d,dtype=torch.long))
  frame,edge=post.compatibility(a,t,g,torch.full((b,),T,device=d,dtype=torch.long))
  parity.append(float((h+p-frame).abs().max()))
  return h,p,edge
 for start in range(0,len(manifest),4):
  rr=manifest[start:start+4];aa=[];tt=[]
  for r in rr:
   path=paths[r['subject']][r['sequence']];assert sha(path)==r['sha256']
   item=torch.load(path,map_location='cpu',weights_only=False)
   sl=slice(r['start']*5,(r['start']+40)*5,5)
   xyz=anim.FK(item['angles'][sl],item['skeleton'],item['trajectory'][sl],data.TOPOLOGY)
   xyz=torch.stack((-xyz[...,1],xyz[...,2],xyz[...,0]),-1).to(d)
   j=torch.zeros(1,40,22,3,device=d)
   j[0,:,7]=xyz[:,21];j[0,:,10]=xyz[:,22];j[0,:,8]=xyz[:,17];j[0,:,11]=xyz[:,18]
   a,t,_=feet_from_world_joints(j);aa.append(a.reshape(2,40,3));tt.append(t.reshape(2,40,3))
  a=torch.cat(aa);t=torch.cat(tt);b=len(a);side=torch.arange(2,device=d).repeat(len(rr))
  lens=torch.full((b,),40,device=d,dtype=torch.long)
  text=encode(clip,[PROMPTS[r['category']] for r in rr],d).repeat_interleave(2,0)
  pm,_=post.geometry_population(text,side);am=enc.anatomical_mean[side]
  fs=[factors(a,t,g) for g in (am,pm)]
  init,prior=post.contact_prior(text,am,side,40)
  for h,p,v in itertools.product(range(2),repeat=3):
   fr=fs[h][0]+fs[p][1];edge=fs[v][2]
   z={k:x.cpu().reshape(len(rr),2,*x.shape[1:]).numpy() for k,x in
    [('init',init),('prior',prior),('frame',fr),('velocity',edge)]}
   z['truth']=cached['truth'][start:start+len(rr)]
   f=features(z);pr={'raw':expit(f[...,0]),'readout':expit(((f-w['mean'])/w['scale'])@w['coef']+w['intercept'])}
   key=f'{h}{p}{v}'
   for label,prob in pr.items():
    out.setdefault(key+'_'+label,[]).extend([scores(x.clip(1e-6,1-1e-6),y) for x,y in zip(prob,z['truth'])])
 groups={}
 for i,r in enumerate(manifest):groups.setdefault((r['subject'],r['sequence']),[]).append(i)
 per={k:[{m:float(np.mean([v[i][m] for i in ix])) for m in v[0]} for ix in groups.values()] for k,v in out.items()}
 keys=('f1','brier','log_loss');paired={}
 for label in ('raw','readout'):
  for name,a,b in [('height','100','000'),('pitch','010','000'),('velocity','001','000'),
   ('height_given_other','111','011'),('pitch_given_other','111','101'),('velocity_given_other','111','110'),('all','111','000')]:
   paired[name+'_'+label]={m:ci([x[m]-y[m] for x,y in zip(per[a+'_'+label],per[b+'_'+label])]) for m in keys}
 result=dict(split=split,n_sequences=len(groups),subjects=sorted({r['subject'] for r in manifest}),max_frame_parity_error=max(parity),
  levels={k:{m:ci([r[m] for r in v]) for m in keys} for k,v in per.items()},paired=paired,
  scope='Bits denote learned-prior geometry for height, pitch, velocity respectively; zero uses fixed SMPL. Contact transition geometry fixed to SMPL. Frozen binary loading readout and raw posterior. Exploratory factor interventions on previously inspected subjects.')
 dump(STORE/f'geometry_physical_factorial_{split}_cases.json',per)
 dump(HERE/f'results/geometry_physical_factorial_{split}.json',result)
 print(json.dumps(paired),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--split',default='confirmation',choices=['development','confirmation']);main(p.parse_args().split)
