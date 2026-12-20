"""Source-clustered probability diagnostics for matched archived physical observations."""
from common import *
from physical import NAMES
from scipy.stats import norm,rayleigh

def load():
 p=baseline.STORE
 def readnp(f):return np.load(f)['observations'].astype(np.float64)
 return dict(recorded=readnp(p/'recorded_24.npz'),ae=readnp(p/'ae_24.npz'),
  teacher=np.concatenate([readnp(p/f'teacher_P0_t25_{i:03d}.npz') for i in range(0,24,4)]),
  generated=np.concatenate([readnp(p/'gen_24_P0_correct_cfg1_d0'/f'batch_{i:03d}.npz') for i in range(0,24,4)]))
def summarize(x,code):
 sid,_,ep,v,mu,sd=x.T
 if code>=10:
  scale=mu/np.sqrt(np.pi/2);pit=rayleigh.cdf(v,scale=scale);ll=rayleigh.logpdf(v,scale=scale)
 else:
  pit=norm.cdf(v,loc=mu,scale=sd);ll=norm.logpdf(v,loc=mu,scale=sd)
 z=(v-mu)/sd
 def stat(ix):
  return dict(zmean=float(z[ix].mean()),zsd=float(z[ix].std()),coverage=float(((pit[ix]>=.025)&(pit[ix]<=.975)).mean()),
   lower_tail=float((pit[ix]<.025).mean()),upper_tail=float((pit[ix]>.975).mean()),nll=float(-ll[ix].mean()))
 groups={int(i):stat(sid==i) for i in np.unique(sid)}
 pp=np.sort(pit);n=len(pp);ks=max(np.max(np.arange(1,n+1)/n-pp),np.max(pp-np.arange(n)/n))
 return dict(observations=n,sources=len(groups),episodes=len(set(zip(sid,ep))),target_mean=float(mu.mean()),
  target_sd=float(sd.mean()),empirical_mean=float(v.mean()),empirical_sd=float(v.std()),
  quantiles=np.quantile(v,[.01,.05,.5,.95,.99]).tolist(),pit_ks_descriptive=float(ks),
  source={k:ci([g[k] for g in groups.values()]) for k in next(iter(groups.values()))}),groups
def main():
 levels=load();out={};groups={}
 for level,x in levels.items():
  out[level]={};groups[level]={}
  for code,name in enumerate(NAMES):
   a=x[x[:,1]==code]
   if len(a)==0:continue
   out[level][name],groups[level][name]=summarize(a,code)
 paired={}
 for name in NAMES:
  paired[name]={}
  for before,after in [('recorded','ae'),('ae','teacher'),('teacher','generated')]:
   a=groups[before].get(name,{});b=groups[after].get(name,{})
   ids=sorted(set(a)&set(b))
   paired[name][after+'_minus_'+before]={k:ci([b[i][k]-a[i][k] for i in ids]) for k in ('zmean','zsd','coverage','nll')} if ids else {}
 result=dict(levels=out,paired=paired,scope='24 matched sources, P0 teacher t25 and native CFG1 draw 0. Fixed supplied P3 states and geometry. Gaussian components and Rayleigh speed magnitude; coverage is central 95% under the virtual target. Source bootstrap, pooled KS descriptive only. State selection and temporal dependence prevent iid interpretation. Generated marginal equality is not entailed by the virtual likelihood.')
 dump(HERE/'results/physical_calibration.json',result)
 print(json.dumps({n:{l:{k:out[l][n]['source'][k] for k in ('zmean','zsd','coverage')} for l in out if n in out[l]} for n in ('contact_height','stick_vx','stick_vz')},indent=2))
if __name__=='__main__':main()
