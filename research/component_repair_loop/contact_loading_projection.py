"""Project the frozen contact chain onto calibrated binary loading marginals."""
from common import *
from models.foot_contact.chain import chain_marginals,chain_log_partition_forward
from contact_loading_readout import features
from sensor_calibration import scores
from scipy.special import expit
import argparse

@torch.no_grad()
def project(init,frame,edge,target,iterations=100):
 # Minimize the chain log partition minus the requested unary expectation.
 # The dual gradient is the difference between current and requested marginals.
 n,t=target.shape;lens=torch.full((n,),t,dtype=torch.long)
 u=torch.zeros_like(target,requires_grad=True)
 indicator=torch.arange(frame.shape[-1],device=frame.device)>0
 opt=torch.optim.LBFGS([u],max_iter=iterations,tolerance_grad=1e-7,tolerance_change=1e-10,
  line_search_fn='strong_wolfe',history_size=20)
 def closure():
  with torch.no_grad():
   fr=frame+u[...,None]*indicator
   gamma,alpha=chain_marginals(init,fr,edge,lens)
   prob=gamma[...,1:].sum(-1)
   value=torch.logsumexp(alpha[:,-1],-1).sum()-(u*target).sum()
   u.grad=prob-target
   return value
 opt.step(closure)
 fr=frame+u.detach()[...,None]*indicator
 gamma,_=chain_marginals(init,fr,edge,lens)
 return fr,gamma[...,1:].sum(-1),u.detach()

def sequence_nll(init,frame,edge,y):
 n,t=y.shape;lens=torch.full((n,),t,dtype=torch.long)
 allowed=(torch.arange(frame.shape[-1])[None,None,:]>0)==y[...,None].bool()
 restricted=frame.masked_fill(~allowed,-1e6)
 return (chain_log_partition_forward(init,frame,edge,lens)-
  chain_log_partition_forward(init,restricted,edge,lens))/t

def main(split):
 torch.set_num_threads(2)
 z=dict(np.load(STORE/f'sensor_{split}.npz'));shape=z['truth'].shape
 w=read(HERE/'repairs/contact_loading_v1.json')
 feat=features(z)
 target=torch.tensor(expit(((feat-np.array(w['mean']))/np.array(w['scale']))@np.array(w['coef'])+
  w['intercept']).clip(1e-5,1-1e-5),dtype=torch.double).reshape(-1,40)
 init,fr,prior,vel=[torch.tensor(z[k],dtype=torch.double).flatten(0,1) for k in ('init','frame','prior','velocity')]
 truth=torch.tensor(z['truth']).reshape(-1,40)
 out=[]
 for start in range(0,len(init),32):
  sl=slice(start,start+32);a,b,c=init[sl],fr[sl],(prior+vel)[sl]
  tilted,p,u=project(a,b,c,target[sl])
  base,_=chain_marginals(a,b,c,torch.full((len(a),),40,dtype=torch.long))
  p0=base[...,1:].sum(-1).clamp(1e-7,1-1e-7)
  sn=sequence_nll(a,b,c,truth[sl]);st=sequence_nll(a,tilted,c,truth[sl])
  pp=target[sl];ind=-(truth[sl]*pp.log()+(1-truth[sl])*torch.log1p(-pp)).mean(-1)
  for i in range(len(a)):
   out.append(dict(base=scores(p0[i].numpy(),truth[sl][i].numpy()),
    projected=scores(p[i].numpy().clip(1e-7,1-1e-7),truth[sl][i].numpy()),
    nll_base=float(sn[i]),nll_projected=float(st[i]),nll_independent=float(ind[i]),
    max_error=float((p[i]-pp[i]).abs().max()),tilt_rms=float(u[i].square().mean().sqrt())))
 manifest=read(STORE/f'sensor_{split}_manifest.json');groups={}
 for i,r in enumerate(manifest):groups.setdefault((r['subject'],r['sequence']),[]).extend([2*i,2*i+1])
 rows=[]
 for (subject,seq),ix in groups.items():
  rows.append(dict(subject=subject,sequence=seq,
   **{k:float(np.mean([out[i][k] for i in ix])) for k in ('nll_base','nll_projected','nll_independent','tilt_rms')},
   **{f'delta_{k}':float(np.mean([out[i]['projected'][k]-out[i]['base'][k] for i in ix])) for k in ('f1','brier','log_loss')}))
 paired={k:ci([r[k] for r in rows]) for k in ('delta_f1','delta_brier','delta_log_loss')}
 paired['sequence_vs_base']=ci([r['nll_projected']-r['nll_base'] for r in rows])
 paired['sequence_vs_independent']=ci([r['nll_projected']-r['nll_independent'] for r in rows])
 err=max(r['max_error'] for r in out)
 result=dict(split=split,sequences=len(rows),subjects=sorted({r['subject'] for r in rows}),paired=paired,
  max_marginal_error=err,gate_pass=bool(err<.001 and paired['delta_brier']['ci95'][1]<0 and
   paired['delta_log_loss']['ci95'][1]<0 and paired['sequence_vs_base']['ci95'][1]<0 and
   paired['sequence_vs_independent']['ci95'][1]<0),
  scope='Binary loading projection. Joint sequence score evaluates temporal usefulness beyond matched frame marginals. Subjects historically exposed; no seven-state truth.')
 dump(STORE/f'contact_loading_projection_{split}_cases.json',rows)
 dump(HERE/f'results/contact_loading_projection_{split}.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','confirmation']);main(p.parse_args().split)
