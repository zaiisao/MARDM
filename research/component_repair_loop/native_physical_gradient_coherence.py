"""Measure per-source local gradient agreement for the existing physical readout."""
from common import *
from native_event_physical_fit import load
from event_physical_mean_terms import observe_mean
from physical_target_projected import decoder

def summarize(gs, train_mean, fitted):
 g=torch.stack(gs).float(); flat=g.flatten(1)
 norm=flat.norm(dim=1); valid=norm>1e-9
 q=flat[valid]/norm[valid,None]
 sim=q@q.T
 off=sim[~torch.eye(len(q),dtype=torch.bool)]
 avg=flat[valid].mean(0)
 tm=train_mean.flatten()
 def cosine(a,b):return float(torch.nn.functional.cosine_similarity(a[None],b[None],dim=1))
 return dict(n=len(g),eligible=int(valid.sum()),norm=ci(norm[valid].tolist()),
  pairwise_cosine_mean=float(off.mean()),pairwise_cosine_quantiles=torch.quantile(off,torch.tensor([.05,.5,.95])).tolist(),
  mean_norm=float(avg.norm()),coherence=float(avg.norm()/norm[valid].mean()),
  alignment_train_mean=ci((q@torch.nn.functional.normalize(tm,dim=0)).tolist()),
  mean_cosine_train=cosine(avg,tm),
  fitted_direction_predicted_change=ci((flat@fitted.flatten()).tolist()))

def main():
 torch.set_num_threads(2);d=device();ae=decoder().to(d)
 p=torch.load(STORE/'physical_root_projector.pt',map_location=d,weights_only=True)
 fitted=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']@p.T
 allg={};checks={};ids={}
 for split,limit in [('train',32),('development',24)]:
  z=load(split,d);gs=[];source=[]
  for start in range(0,min(limit,len(z['x'])),4):
   ix=np.arange(start,min(start+4,limit,len(z['x'])))
   x=z['x'][ix].detach().requires_grad_(True);f=z['features'][ix].detach()
   l,st,geo=[z[k][ix] for k in ('length','states','geometry')]
   s,_,_,_,has,_=observe_mean(ae,x,l,st,geo,z['m'],z['sd'])
   for k,j in enumerate(ix):
    if not bool(has[k]):continue
    dx=torch.autograd.grad(s[k]/s[k].detach().clamp_min(1e-6),x,retain_graph=True)[0][k].detach()
    grad=(f[k].T@dx)@p.T
    gs.append(grad.cpu());source.append(z['ids'][j])
    if split=='train' and len(checks)<4:
     direction=grad/(grad.norm().clamp_min(1e-12))
     with torch.no_grad():
      base=observe_mean(ae,x.detach(),l,st,geo,z['m'],z['sd'])[0][k]
      fd={}
      for eps in (1e-4,3e-5,1e-5,3e-6,1e-6):
       delta=torch.zeros_like(x);delta[k]=(f[k]@(direction@p))*eps
       sp=observe_mean(ae,x.detach()+delta,l,st,geo,z['m'],z['sd'])[0][k]
       sm=observe_mean(ae,x.detach()-delta,l,st,geo,z['m'],z['sd'])[0][k]
       fd[str(eps)]=float((sp-sm)/(2*eps*base.clamp_min(1e-6)))
      checks[str(z['ids'][j])]=dict(analytic=float((grad*direction).sum()),
       baseline_recompute_delta=float(base-s[k].detach()),central_difference=fd)

  allg[split]=gs;ids[split]=source
 tm=torch.stack(allg['train']).mean(0)
 out={k:summarize(v,tm,fitted.cpu()) for k,v in allg.items()}
 out.update(finite_difference=checks,source_ids=ids,scope='Local gradients at zero readout; no confirmation sources.')
 dump(HERE/'results/native_physical_gradient_coherence_checked.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
