"""Double-precision centered check of the cached physical readout gradient."""
from common import *
from native_event_physical_fit import load
from event_physical_mean_terms import observe_mean
from physical_target_projected import decoder

def main():
 torch.set_num_threads(2);d=device();ae=decoder().to(d).double()
 z=load('train',d);p=torch.load(STORE/'physical_root_projector.pt',map_location=d,weights_only=True).double()
 x=z['x'][:4].double().detach().requires_grad_(True);f=z['features'][:4].double()
 l,st,g=[z[k][:4] for k in ('length','states','geometry')];g=g.double()
 m,sd=z['m'].double(),z['sd'].double()
 s,_,_,_,has,_=observe_mean(ae,x,l,st,g,m,sd);out={}
 for k in range(4):
  if not bool(has[k]):continue
  dx=torch.autograd.grad(s[k]/s[k].detach().clamp_min(1e-6),x,retain_graph=True)[0][k]
  grad=(f[k].T@dx)@p.T;direction=grad/grad.norm().clamp_min(1e-12)
  with torch.no_grad():
   delta=torch.zeros_like(x);delta[k]=f[k]@(direction@p)
   fd={}
   for eps in (1e-3,1e-4,1e-5,1e-6):
    sp=observe_mean(ae,x.detach()+eps*delta,l,st,g,m,sd)[0][k]
    sm=observe_mean(ae,x.detach()-eps*delta,l,st,g,m,sd)[0][k]
    fd[str(eps)]=float((sp-sm)/(2*eps*s[k].detach().clamp_min(1e-6)))
   out[z['ids'][k]]=dict(analytic=float(grad.norm()),central_difference=fd)
 dump(HERE/'results/native_gradient_precision_check.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
