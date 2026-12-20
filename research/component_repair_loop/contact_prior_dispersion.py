"""Check source-level predictive dispersion of the frozen contact prior."""
from common import *
def stats(paths,lengths):
 # paths [source,draw,side,time]
 out=[]
 for p,n in zip(paths,lengths):
  p=p[...,:n];g=p!=0
  out.append(np.stack((g[:,0].mean(-1),g[:,1].mean(-1),
   (g[:,0]^g[:,1]).mean(-1),(np.diff(p,axis=-1)!=0).mean((1,2)),
   g[:,:,:n//3].mean((1,2))-g[:,:,-n//3:].mean((1,2)),
   g[:,0].mean(-1)-g[:,1].mean(-1)),axis=-1))
 return np.stack(out)
def sample(z,reps=64):
 torch.set_num_threads(2);rng=torch.Generator().manual_seed(2026122043)
 edge=torch.tensor(z['edges']);init=torch.tensor(z['init']);b=len(init)
 bi=torch.arange(b)[:,None,None].expand(b,reps,2)
 side=torch.arange(2)[None,None,:].expand(b,reps,2)
 def draw(lp):
  u=torch.rand(b,reps,2,1,generator=rng)
  return (u>lp.softmax(-1).cumsum(-1)).sum(-1).clamp_max(6)
 cur=draw(init[:,None].expand(-1,reps,-1,-1));paths=[cur]
 for t in range(195):
  cur=draw(edge[bi,side,t,cur]);paths.append(cur)
 return torch.stack(paths,-1).numpy()
def main():
 z=dict(np.load(STORE/'contact_development.npz'));paths=sample(z)
 pred=stats(paths,z['lengths']);truth=stats(z['paths'][:,None],z['lengths'])[:,0]
 lo,hi=np.quantile(pred,[.05,.95],axis=1);mean=pred.mean(1);sd=pred.std(1)
 names=['left_occupancy','right_occupancy','alternation','switch_rate','early_minus_late','laterality']
 result={}
 for i,k in enumerate(names):
  result[k]=dict(coverage=ci(((truth[:,i]>=lo[:,i])&(truth[:,i]<=hi[:,i])).astype(float)),
   bias=ci(mean[:,i]-truth[:,i]),absolute_error=ci(np.abs(mean[:,i]-truth[:,i])),
   mean_predictive_sd=ci(sd[:,i]),residual_sd=float(np.std(truth[:,i]-mean[:,i])),
   mean_interval_width=ci(hi[:,i]-lo[:,i]))
 out=dict(n=len(truth),draws=64,metrics=result,scope='Model-derived posterior path versus native prior predictive distribution. Source bootstrap; coverage is descriptive, not independent truth.')
 np.savez_compressed(STORE/'contact_prior_dispersion.npz',predictive=pred,observed=truth)
 dump(HERE/'results/contact_prior_dispersion.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
