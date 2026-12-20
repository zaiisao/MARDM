"""Localize geometry effects in contact inference to emissions or transitions."""
from common import *
from sensor_calibration import UP,PROMPTS,scores
from contact_loading_readout import features
from diagnostics.components import text_encoder,encode
from models.foot_contact.inference import feet_from_world_joints
from scipy.special import expit
import argparse

@torch.inference_mode()
def main(split):
 sys.path.insert(0,str(UP));import anim,data
 d=device();post=baseline.models(d,generator=False);enc=post.geometry_encoder;clip=text_encoder(d)
 manifest=read(STORE/f'sensor_{split}_manifest.json');cached=dict(np.load(STORE/f'sensor_{split}.npz'))
 paths={s:{p.stem:p for p in data.Subject.from_id(s).preprocessed_files()} for s in {r['subject'] for r in manifest}}
 w=dict(np.load(STORE/'contact_loading_readout.npz'));out={}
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
  qm,_=enc(a,t,lens,side);pm,_=post.geometry_population(text,side)
  geo={'A':enc.anatomical_mean[side],'P':pm,'Q':qm}
  frames={k:post.compatibility(a,t,g,lens) for k,g in geo.items()}
  priors={k:post.contact_prior(text,g,side,40) for k,g in geo.items()}
  for em,tr in [('A','A'),('A','P'),('P','A'),('P','P'),('Q','Q')]:
   fr,vel=frames[em];init,prior=priors[tr]
   z={k:v.cpu().reshape(len(rr),2,*v.shape[1:]).numpy() for k,v in [('init',init),('prior',prior),('frame',fr),('velocity',vel)]}
   z['truth']=cached['truth'][start:start+len(rr)]
   f=features(z);preds={'raw':expit(f[...,0]),'readout':expit(((f-w['mean'])/w['scale'])@w['coef']+w['intercept'])}
   for label,p in preds.items():
    out.setdefault(em+tr+'_'+label,[]).extend([scores(v.clip(1e-6,1-1e-6),y) for v,y in zip(p,z['truth'])])
 groups={}
 for i,r in enumerate(manifest):groups.setdefault((r['subject'],r['sequence']),[]).append(i)
 per={k:[{m:float(np.mean([v[i][m] for i in ix])) for m in v[0]} for ix in groups.values()] for k,v in out.items()}
 metrics=('f1','brier','log_loss');pairs={}
 for label in ('raw','readout'):
  for name,a,b in [('emission_at_A','PA','AA'),('transition_at_A','AP','AA'),('emission_at_P','PP','AP'),('transition_at_P','PP','PA'),('total','PP','AA'),('posterior_vs_prior','QQ','PP')]:
   aa=a+'_'+label;bb=b+'_'+label
   pairs[name+'_'+label]={m:ci([x[m]-y[m] for x,y in zip(per[aa],per[bb])]) for m in metrics}
 result=dict(split=split,n_sequences=len(groups),subjects=sorted({r['subject'] for r in manifest}),
  levels={k:{m:ci([r[m] for r in v]) for m in metrics} for k,v in per.items()},paired=pairs,
  scope='A anatomical mean, P learned prior mean, Q motion posterior mean. First letter controls physical likelihood geometry, second contact-transition geometry. Crossed combinations are diagnostic interventions, not normalized anatomical models. Binary loading labels only; readout frozen on Q. Previously inspected subjects.')
 dump(STORE/f'geometry_contact_factorial_{split}_cases.json',per);dump(HERE/f'results/geometry_contact_factorial_{split}.json',result)
 print(json.dumps(pairs),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--split',default='confirmation',choices=['development','confirmation']);main(p.parse_args().split)
