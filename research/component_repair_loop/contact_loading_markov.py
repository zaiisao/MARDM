"""Calibrate binary loading marginals while retaining adjacent-state odds ratios."""
from common import *
from models.foot_contact.chain import chain_marginals
from contact_loading_readout import features
from contact_loading_projection import sequence_nll
from sensor_calibration import scores
from scipy.special import expit
import argparse

def log_binary_odds(init,frame,edge):
 n,t,k=frame.shape
 lens=torch.full((n,),t,dtype=torch.long)
 _,alpha=chain_marginals(init,frame,edge,lens)
 beta=frame.new_zeros(n,k);bs=[beta]
 for i in range(t-2,-1,-1):
  beta=torch.logsumexp(edge[:,i]+frame[:,i+1,None,:]+beta[:,None,:],-1)
  bs.append(beta)
 beta=torch.stack(bs[::-1],1)
 logpair=alpha[:,:-1,:,None]+edge+frame[:,1:,None,:]+beta[:,1:,None,:]
 v=[]
 for a,b in ((slice(0,1),slice(0,1)),(slice(0,1),slice(1,None)),
             (slice(1,None),slice(0,1)),(slice(1,None),slice(1,None))):
  v.append(torch.logsumexp(logpair[:,:,a,b].flatten(-2),-1))
 return v[0]+v[3]-v[1]-v[2]

def pair_tables(p,q,logodds):
 # Solve the unique feasible 2x2 table with these marginals and odds ratio.
 lo=(p+q-1).clamp_min(0);hi=torch.minimum(p,q)
 target=logodds.clamp(-30,30)
 for _ in range(64):
  x=(lo+hi)/2
  odds=x.clamp_min(1e-300).log()+(1-p-q+x).clamp_min(1e-300).log()-(p-x).clamp_min(1e-300).log()-(q-x).clamp_min(1e-300).log()
  lo=torch.where(odds<target,x,lo);hi=torch.where(odds<target,hi,x)
 x=(lo+hi)/2
 return torch.stack((1-p-q+x,q-x,p-x,x),-1).reshape(*p.shape,2,2).clamp_min(1e-15)

def main(split,weight=1.,tag="markov",constant=False):
 torch.set_num_threads(2);z=dict(np.load(STORE/f'sensor_{split}.npz'))
 w=read(HERE/'repairs/contact_loading_v1.json');f=features(z)
 p=torch.tensor(expit(((f-np.array(w['mean']))/np.array(w['scale']))@np.array(w['coef'])+w['intercept'])
  .clip(1e-5,1-1e-5),dtype=torch.double).reshape(-1,40)
 init,fr,prior,vel=[torch.tensor(z[k],dtype=torch.double).flatten(0,1) for k in ('init','frame','prior','velocity')]
 edge=prior+vel;y=torch.tensor(z['truth']).reshape(-1,40).long()
 odds=log_binary_odds(init,fr,edge);tables=pair_tables(p[:,:-1],p[:,1:],(torch.ones_like(odds) if constant else odds.clamp(-30,30))*weight)
 err=max(float((tables.sum(-1)[...,1]-p[:,:-1]).abs().max()),float((tables.sum(-2)[...,1]-p[:,1:]).abs().max()))
 start=torch.stack((1-p[:,0],p[:,0]),-1)
 trans=tables/torch.stack((1-p[:,:-1],p[:,:-1]),-1)[...,None]
 ix=torch.arange(len(y))[:,None];tt=torch.arange(39)[None,:]
 nll=-(start[ix[:,0],y[:,0]].log()+trans[ix,tt,y[:,:-1],y[:,1:]].log().sum(-1))/40
 base=sequence_nll(init,fr,edge,y)
 independent=-(y*p.log()+(1-y)*torch.log1p(-p)).mean(-1)
 manifest=read(STORE/f'sensor_{split}_manifest.json');groups={}
 for i,r in enumerate(manifest):groups.setdefault((r['subject'],r['sequence']),[]).extend((2*i,2*i+1))
 rows=[dict(subject=s,sequence=q,vs_base=float((nll[ix]-base[ix]).mean()),
  vs_independent=float((nll[ix]-independent[ix]).mean()),nll=float(nll[ix].mean())) for (s,q),ix in groups.items()]
 stats={k:ci([r[k] for r in rows]) for k in ('vs_base','vs_independent','nll')}
 out=dict(split=split,temporal_weight=weight,sequences=len(rows),subjects=sorted({r['subject'] for r in rows}),stats=stats,
  marginal_error=err,odds_clipped_fraction=float((odds.abs()>30).double().mean()),
  gate_pass=bool(err<1e-8 and stats['vs_base']['ci95'][1]<0 and stats['vs_independent']['ci95'][1]<0),
  scope='Binary loading Markov approximation with calibrated unary marginals and original adjacent odds. Does not define seven-state truth.')
 dump(STORE/f'contact_loading_{tag}_{split}_cases.json',rows)
 dump(HERE/f'results/contact_loading_{tag}_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','confirmation']);main(p.parse_args().split)
