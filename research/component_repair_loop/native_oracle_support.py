"""Measure train-defined feature support for the shared native readout."""
from common import *
from native_oracle_scale import load_z
from native_absolute_event_fit import prepare
from physical_target_projected import decoder
from native_oracle_distill_expanded import feat
from scipy.stats import spearmanr

def aug(f,m):
 x=(f-m['mu'])/m['sd']
 return torch.cat((x,torch.ones(*x.shape[:-1],1,device=x.device)),-1).double()

@torch.no_grad()
def main():
 torch.set_num_threads(2);d=device();z=load_z()
 m=torch.load(STORE/'native_oracle_scale_fit.pt',map_location=d,weights_only=True)
 xx=[];ids=[];plans=[]
 for i in range(len(z['ids'])):
  n=int(z['length'][i]//4)
  for k in range(4):
   xx.append(aug(feat(z,i,k,n),m));ids.extend([i]*n);plans.append((i,k,n))
 a=torch.cat(xx);ids=torch.tensor(ids,device=d)
 eye=torch.eye(a.shape[-1],device=d,dtype=a.dtype);held=[]
 for fold in range(4):
  keep=ids%4!=fold
  chol=torch.linalg.cholesky(a[keep].T@a[keep]+eye)
  for (i,k,n),x in zip(plans,xx):
   if i%4!=fold:continue
   h=(x*torch.cholesky_solve(x.T,chol).T).sum(-1)
   held.append(float(h.max()))
 threshold=float(np.quantile(held,.95))
 chol=torch.linalg.cholesky(a.T@a+eye)
 ae=decoder().to(d);dev=prepare('development',d,ae)
 cases={r['id']:r for r in read(STORE/'native_oracle_scale_development_cases.json')}
 rows=[]
 for i,cid in enumerate(dev['ids']):
  n=int(dev['length'][i]//4);lev=[]
  for k in range(4):
   x=aug(feat(dev,i,k,n),m);lev.append(float((x*torch.cholesky_solve(x.T,chol).T).sum(-1).max()))
  rows.append(dict(id=cid,leverage=max(lev),plan_leverage=lev,root=cases[cid]['root'],speed_ratio=cases[cid]['speed_ratio']))
 rho=float(spearmanr([r['leverage'] for r in rows],[r['root'] for r in rows]).statistic)
 out=dict(threshold=threshold,train_crossfold_max_quantiles=np.quantile(held,[0,.5,.95,1]).tolist(),
  development_root_spearman=rho,development=rows,
  scope='Four source folds, ridge leverage of standardized token features. Threshold is the predeclared 95th percentile of training held-out plan maxima.')
 dump(HERE/'results/native_oracle_support.json',out)
 torch.save(dict(chol=chol.cpu(),threshold=threshold),STORE/'native_oracle_support.pt')
 print(json.dumps({k:v for k,v in out.items() if k!='development'}),flush=True)
if __name__=='__main__':main()
