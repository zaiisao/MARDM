"""Fit a scoped binary loading readout from frozen posterior evidence."""
from common import *
from models.foot_contact.chain import chain_marginals
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sensor_calibration import scores
import argparse
def features(z):
 arrays=[torch.tensor(z[k]).flatten(0,1).double() for k in ('init','prior','frame','velocity')]
 init,prior,frame,vel=arrays;n=len(init);lens=torch.full((n,),40,dtype=torch.long)
 zero=torch.zeros_like(frame);zedge=torch.zeros_like(vel)
 def odds(fr,ed):
  gamma,_=chain_marginals(init,fr,ed,lens)
  p=gamma[...,1:].sum(-1).clamp(1e-7,1-1e-7)
  return torch.logit(p)
 full=odds(frame,prior+vel);prioronly=odds(zero,prior)
 frame_evidence=torch.logsumexp(frame[...,1:],-1)-frame[...,0]
 # The frame evidence alone and temporal prior are distinct fixed model quantities.
 return torch.stack((full,prioronly,frame_evidence),-1).clamp(-20,20).reshape(*z['truth'].shape,3).numpy()
def fit():
 torch.set_num_threads(2);z=dict(np.load(STORE/'sensor_train.npz'));x=features(z).reshape(-1,3);y=z['truth'].reshape(-1)
 scaler=StandardScaler().fit(x);model=LogisticRegression(C=1.,max_iter=200).fit(scaler.transform(x),y)
 np.savez(STORE/'contact_loading_readout.npz',mean=scaler.mean_,scale=scaler.scale_,coef=model.coef_[0],intercept=model.intercept_[0])
def evaluate(split):
 torch.set_num_threads(2);z=dict(np.load(STORE/f'sensor_{split}.npz'))
 x=features(z);w=dict(np.load(STORE/'contact_loading_readout.npz'))
 from scipy.special import expit
 pred=expit(((x-w['mean'])/w['scale'])@w['coef']+w['intercept'])
 base=expit(x[...,0]);base=np.clip(base,1e-6,1-1e-6);pred=np.clip(pred,1e-6,1-1e-6)
 manifest=read(STORE/f'sensor_{split}_manifest.json');groups={}
 for i,r in enumerate(manifest):groups.setdefault((r['subject'],r['sequence']),[]).append(i)
 rows=[]
 for (sub,seq),ix in groups.items():
  a=[scores(base[i],z['truth'][i]) for i in ix];b=[scores(pred[i],z['truth'][i]) for i in ix]
  rows.append(dict(subject=sub,sequence=seq,baseline={k:float(np.mean([v[k] for v in a])) for k in a[0]},
   repair={k:float(np.mean([v[k] for v in b])) for k in b[0]}))
 paired={k:ci([r['repair'][k]-r['baseline'][k] for r in rows]) for k in ('f1','brier','log_loss')}
 out=dict(split=split,subjects=sorted({r['subject'] for r in rows}),paired=paired,
  baseline={k:ci([r['baseline'][k] for r in rows]) for k in paired},repair={k:ci([r['repair'][k] for r in rows]) for k in paired},
  scope='Independent binary loading readout only. Not a calibrated seven-state chain or anatomical ground truth. Bootstrap sequences within a small number of subjects.')
 out['gate_pass']=bool(paired['f1']['ci95'][0]>=-.02 and paired['brier']['ci95'][1]<0 and paired['log_loss']['ci95'][1]<0)
 dump(STORE/f'contact_loading_{split}_cases.json',rows);dump(HERE/f'results/contact_loading_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','evaluate']);p.add_argument('--split',default='development');a=p.parse_args()
 fit() if a.stage=='fit' else evaluate(a.split)
