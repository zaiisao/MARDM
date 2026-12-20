"""Calibrate one normalized bilateral potential against rollout alternation."""
from common import *
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits
from contact_joint_residual import *
import argparse
XOR=np.not_equal(np.arange(7)[:,None]>0,np.arange(7)[None,:]>0).astype(float)
def prep(z):
 return np.exp(z['init'].astype(np.float64)),np.exp(z['edges'].astype(np.float64)),z['lengths']
def moments(pre,k):
 init,e,length=pre
 alpha=init[:,0,:,None]*init[:,1,None,:];pot=np.exp(k*XOR)
 total=np.zeros(len(length));occ=np.zeros((len(length),2));both=np.zeros(len(length))
 for t in range(195):
  l=e[:,0,t];r=e[:,1,t]
  norm=(l@pot)@r.transpose(0,2,1)
  alpha=pot*(l.transpose(0,2,1)@(alpha/norm)@r)
  active=t+1<length
  total+=active*(alpha*XOR).sum((1,2))
  occ[:,0]+=active*alpha[:,1:,:].sum((1,2));occ[:,1]+=active*alpha[:,:,1:].sum((1,2))
  both+=active*alpha[:,1:,1:].sum((1,2))
 den=np.maximum(length-1,1)
 return np.column_stack((total/den, both/den,occ[:,0]/den,occ[:,1]/den))
def target(z):
 p=z['paths'];n=z['lengths'];out=[]
 for x,l in zip(p,n):
  g=x[:,1:l]>0
  out.append([(g[0]^g[1]).mean(),(g[0]&g[1]).mean(),g[0].mean(),g[1].mean()])
 return np.asarray(out)
def score(z,k):
 p=z['paths'];e=np.exp(z['edges'].astype(np.float64));out=[]
 for i,n in enumerate(z['lengths']):
  t=np.arange(1,n);prev=p[i,:,t-1];cur=p[i,:,t]
  if prev.shape[0]!=2:prev=prev.T;cur=cur.T
  l=e[i,0,t-1,prev[0]];r=e[i,1,t-1,prev[1]]
  norm=((l@np.exp(k*XOR))*r).sum(-1)
  out.append(float((k*XOR[cur[0],cur[1]]-np.log(norm)).mean()))
 return out
def fit():
 z=dict(np.load(STORE/'contact_train.npz'));pre=prep(z);y=target(z)[:,0]
 with threadpool_limits(limits=2):
  def obj(k):return float(np.mean((moments(pre,k)[:,0]-y)**2))
  res=minimize_scalar(obj,bounds=(-3,3),method='bounded',options={'xatol':1e-4})
 dump(STORE/'contact_moment_fit.json',dict(k=float(res.x),objective=float(res.fun),baseline_objective=obj(0.),success=bool(res.success),
  definition='One scalar normalized joint log potential on current grounded XOR; fitted by training source rollout alternation squared error.'))
def evaluate(split):
 z=dict(np.load(STORE/f'contact_{split}.npz'));k=read(STORE/'contact_moment_fit.json')['k']
 with threadpool_limits(limits=2):
  pre=prep(z);a=moments(pre,0);b=moments(pre,k);y=target(z);g=score(z,k)
 names=['alternation','both_ground','left','right']
 out=dict(k=k,score_gain=ci(g),baseline_error={n:ci(abs(a[:,i]-y[:,i])) for i,n in enumerate(names)},
  repair_error={n:ci(abs(b[:,i]-y[:,i])) for i,n in enumerate(names)},
  error_change={n:ci(abs(b[:,i]-y[:,i])-abs(a[:,i]-y[:,i])) for i,n in enumerate(names)},
  scope='Exact expected rollout moments versus one frozen posterior path per source; model-relative only. Transition-only moments exclude first frame.')
 out['gate_pass']=bool(out['error_change']['alternation']['ci95'][1]<0 and out['score_gain']['ci95'][0]>=-.01 and all(v['ci95'][1]<=.05 for v in out['error_change'].values()))
 dump(STORE/f'contact_moment_{split}_cases.json',dict(baseline=a.tolist(),repair=b.tolist(),target=y.tolist(),score_gain=g))
 dump(HERE/f'results/contact_moment_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 torch.set_num_threads(2)
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','evaluate']);p.add_argument('--split',default='development');a=p.parse_args()
 fit() if a.stage=='fit' else evaluate(a.split)
