"""Compare contact-loading prediction under alternative geometry distributions."""
from common import *
from sensor_calibration import UP,PROMPTS
from contact_loading_readout import features
from sensor_calibration import scores
from diagnostics.components import text_encoder,encode
from models.foot_contact.inference import feet_from_world_joints
from scipy.special import expit
import argparse

@torch.inference_mode()
def main(split):
 sys.path.insert(0,str(UP));import anim,data
 d=device();post=baseline.models(d,generator=False);enc=post.geometry_encoder;clip=text_encoder(d)
 manifest=read(STORE/f'sensor_{split}_manifest.json')
 cached=dict(np.load(STORE/f'sensor_{split}.npz'))
 paths={}
 for subject in sorted({r['subject'] for r in manifest}):
  paths[subject]={p.stem:p for p in data.Subject.from_id(subject).preprocessed_files()}
 readout=dict(np.load(STORE/'contact_loading_readout.npz'))
 rng=torch.Generator(device=d).manual_seed(2026122061)
 alltext=encode(clip,[PROMPTS[r['category']] for r in manifest],d)
 perm=torch.tensor(np.random.default_rng(2026122062).permutation(len(manifest)),device=d)
 train=dict(np.load(STORE/'geometry_train.npz'))
 ts=torch.tensor(train['side'],device=d).long();tm=torch.tensor(train['pm'],device=d);tc=torch.tensor(train['pc'],device=d)
 pooled=[]
 for side_id in range(2):
  m=tm[ts==side_id];c=tc[ts==side_id];mu=m.mean(0)
  cov=(c@c.transpose(-1,-2)).mean(0)+(m-mu).T@(m-mu)/len(m)
  pooled.append((mu,torch.linalg.cholesky(cov)))
 results={};parity=[]
 for start in range(0,len(manifest),4):
  rr=manifest[start:start+4];aa=[];tt=[];caps=[]
  for r in rr:
   path=paths[r['subject']][r['sequence']]
   assert sha(path)==r['sha256']
   item=torch.load(path,map_location='cpu',weights_only=False)
   sl=slice(r['start']*5,(r['start']+40)*5,5)
   xyz=anim.FK(item['angles'][sl],item['skeleton'],item['trajectory'][sl],data.TOPOLOGY)
   xyz=torch.stack((-xyz[...,1],xyz[...,2],xyz[...,0]),-1).to(d)
   j=torch.zeros(1,40,22,3,device=d)
   j[0,:,7]=xyz[:,21];j[0,:,10]=xyz[:,22];j[0,:,8]=xyz[:,17];j[0,:,11]=xyz[:,18]
   a,t,_=feet_from_world_joints(j);aa.append(a.reshape(2,40,3));tt.append(t.reshape(2,40,3));caps.append(PROMPTS[r['category']])
  a=torch.cat(aa);t=torch.cat(tt);b=len(a);side=torch.arange(2,device=d).repeat(len(rr))
  lens=torch.full((b,),40,device=d,dtype=torch.long)
  text=encode(clip,caps,d).repeat_interleave(2,0)
  qm,qc=enc(a,t,lens,side);pm,pc=post.geometry_population(text,side)
  am=enc.anatomical_mean[side];ac=enc.anatomical_chol[side]
  sm,sch=post.geometry_population(alltext[perm[start:start+len(rr)]].repeat_interleave(2,0),side)
  gm=torch.stack([v[0] for v in pooled])[side];gc=torch.stack([v[1] for v in pooled])[side]
  eps=torch.randn(8,b,6,device=d,generator=rng)
  for name,mu,ch in [('anatomy',am,ac),('prior',pm,pc),('posterior',qm,qc),('shuffled',sm,sch),('pooled',gm,gc)]:
   preds={'mean':[],'draw':[]};raw={'mean':[],'draw':[]}
   for draw in range(-1,8):
    g=mu if draw<0 else mu+torch.einsum('bij,bj->bi',ch,eps[draw])
    frame,vel=post.compatibility(a,t,g,lens);init,prior=post.contact_prior(text,g,side,40)
    if name=='posterior' and draw<0:
     ix=slice(start,start+len(rr))
     for k,v in [('init',init),('prior',prior),('frame',frame),('velocity',vel)]:
      parity.append(float((v.cpu().reshape_as(torch.tensor(cached[k][ix]))-torch.tensor(cached[k][ix])).abs().max()))
    z={k:v.cpu().reshape(len(rr),2,*v.shape[1:]).numpy() for k,v in
      [('init',init),('prior',prior),('frame',frame),('velocity',vel)]}
    z['truth']=cached['truth'][start:start+len(rr)]
    f=features(z);p=expit(((f-readout['mean'])/readout['scale'])@readout['coef']+readout['intercept'])
    rawp=expit(f[...,0])
    typ='mean' if draw<0 else 'draw';preds[typ].append(p);raw[typ].append(rawp)
   for typ in ('mean','draw'):
    for reader,arr in [('readout',preds[typ]),('raw',raw[typ])]:
     pred=np.mean(arr,axis=0).clip(1e-6,1-1e-6);key=name+'_'+typ+'_'+reader
     results.setdefault(key,[]).extend([scores(p,y) for p,y in zip(pred,z['truth'])])
 groups={}
 for i,r in enumerate(manifest):groups.setdefault((r['subject'],r['sequence']),[]).append(i)
 per={k:[{m:float(np.mean([v[i][m] for i in ix])) for m in v[0]} for ix in groups.values()] for k,v in results.items()}
 keys=('f1','brier','log_loss')
 out=dict(split=split,n_sequences=len(groups),subjects=sorted({r['subject'] for r in manifest}),max_cache_parity_error=max(parity),
  levels={k:{m:ci([r[m] for r in v]) for m in keys} for k,v in per.items()},paired={})
 for typ in ('mean','draw'):
  for reader in ('raw','readout'):
   for label in ('anatomy','prior','shuffled','pooled'):
    a=label+'_'+typ+'_'+reader;b='posterior_'+typ+'_'+reader
    out['paired'][a+'-minus-'+b]={m:ci([x[m]-y[m] for x,y in zip(per[a],per[b])]) for m in keys}
 for typ in ('mean','draw'):
  for reader in ('raw','readout'):
   for label in ('anatomy','shuffled','pooled'):
    a=label+'_'+typ+'_'+reader;b='prior_'+typ+'_'+reader
    out['paired'][a+'-minus-'+b]={m:ci([x[m]-y[m] for x,y in zip(per[a],per[b])]) for m in keys}
 out['scope']='Independent binary loading only. Previously inspected subjects, sequence bootstrap within few subjects. Geometry text alone is shuffled or replaced with training-only pooled moments; contact-prior text remains correct. Eight matched geometry draws averaged as probabilities; frozen readout was fitted on posterior-mean geometry. Approximate Xsens landmarks and coarse text.'
 dump(STORE/f'geometry_sensor_text_{split}_cases.json',per);dump(HERE/f'results/geometry_sensor_text_{split}.json',out)
 print(json.dumps(out['paired']),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--split',choices=['development','confirmation'],default='development');main(p.parse_args().split)
