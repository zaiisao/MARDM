"""Locate binary loading disagreement in frozen frame and temporal evidence."""
from common import *
from models.foot_contact.chain import chain_marginals
from contact_loading_readout import features
from scipy.special import expit
import argparse

def main(split):
 torch.set_num_threads(2);z=dict(np.load(STORE/f'sensor_{split}.npz'));w=read(HERE/'repairs/contact_loading_v1.json')
 f=features(z);p=expit(((f-np.array(w['mean']))/np.array(w['scale']))@np.array(w['coef'])+w['intercept'])
 y=z['truth'].astype(bool);fr=z['frame'];margin=fr[...,1:].max(-1)-fr[...,0]
 soft=torch.logsumexp(torch.tensor(fr[...,1:]),-1).numpy()-fr[...,0]
 a,b,c,d=[torch.tensor(z[k],dtype=torch.double).flatten(0,1) for k in ('init','frame','prior','velocity')]
 gamma,_=chain_marginals(a,b,c+d,torch.full((len(a),),40))
 full=gamma[...,1:].sum(-1).numpy().reshape(y.shape)
 metrics={}
 for name,pred in [('frame_softmax',expit(soft)),('full_chain',full),('loading_readout',p)]:
  eps=1e-7;pr=pred.clip(eps,1-eps)
  metrics[name]=dict(brier=((pr-y)**2).mean((1,2)),log_loss=(-(y*np.log(pr)+(~y)*np.log1p(-pr))).mean((1,2)),
   accuracy=((pr>=.5)==y).mean((1,2)))
 metrics['frame_margin']=dict(loaded=(margin*y).sum((1,2))/y.sum((1,2)).clip(1),
  unloaded=(margin*~y).sum((1,2))/(~y).sum((1,2)).clip(1))
 metrics['disagreement']=dict(readout_loaded_frame_air=((p>=.5)&(margin<0)).mean((1,2)),
  readout_air_frame_loaded=((p<.5)&(margin>=0)).mean((1,2)))
 manifest=read(STORE/f'sensor_{split}_manifest.json');groups={}
 for i,r in enumerate(manifest):groups.setdefault((r['subject'],r['sequence']),[]).append(i)
 rows=[]
 for (sub,seq),ix in groups.items():
  rows.append(dict(subject=sub,sequence=seq,metrics={n:{k:float(v[ix].mean()) for k,v in vals.items()} for n,vals in metrics.items()}))
 out=dict(split=split,subjects=sorted({r['subject'] for r in rows}),sequences=len(rows),
  metrics={n:{k:ci([r['metrics'][n][k] for r in rows]) for k in vals} for n,vals in metrics.items()},
  scope='Frame scores combine height and pitch at frozen effective geometry. Loading is independent binary sensor truth; frame softmax assumes equal state weights and is diagnostic only.')
 dump(STORE/f'contact_loading_frame_audit_{split}_cases.json',rows)
 dump(HERE/f'results/contact_loading_frame_audit_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','confirmation']);main(p.parse_args().split)
