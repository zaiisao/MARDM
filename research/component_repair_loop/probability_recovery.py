"""Synthetic parameter recovery under the actual ordered Gaussian factors."""
from common import *
from models.foot_contact.geometry_distributions import full_covariance_kl
from torch.distributions import Normal,MultivariateNormal,kl_divergence
from torch.nn import functional as F
def main():
 torch.set_num_threads(2);torch.manual_seed(20261229)
 post=baseline.models(torch.device('cpu'),generator=False)
 sd=torch.stack([post.scales()[k+'_speed_sd'].detach() for k in ('stick','slide','free')]).double()
 train=torch.randn(6000,3,dtype=torch.float64)*sd;test=torch.randn(6000,3,dtype=torch.float64)*sd
 raw=torch.tensor([-2.,-1.,0.],dtype=torch.float64,requires_grad=True)
 def scales():
  v=F.softplus(raw)+1e-4
  return v.cumsum(0)
 init=scales().detach().clone()
 opt=torch.optim.LBFGS([raw],max_iter=80,line_search_fn='strong_wolfe')
 def closure():
  opt.zero_grad();loss=-Normal(0.,scales()).log_prob(train).mean();loss.backward();return loss
 opt.step(closure);fit=scales().detach()
 qmu=torch.randn(8,6,dtype=torch.float64);pmu=torch.randn_like(qmu)
 q=torch.tril(torch.randn(8,6,6,dtype=torch.float64)*.2)+torch.eye(6,dtype=torch.float64)
 p=torch.tril(torch.randn(8,6,6,dtype=torch.float64)*.2)+torch.eye(6,dtype=torch.float64)*1.3
 actual=full_covariance_kl(qmu,q,pmu,p)
 expected=kl_divergence(MultivariateNormal(qmu,scale_tril=q),MultivariateNormal(pmu,scale_tril=p))
 err=float((actual-expected).abs().max());assert err<1e-10
 out=dict(target_sd=sd.tolist(),initial_sd=init.tolist(),fitted_sd=fit.tolist(),
  relative_error=((fit-sd)/sd).tolist(),
  heldout_coverage=((test.abs()<=1.959964*fit).double().mean(0)).tolist(),
  heldout_nll=dict(initial=float(-Normal(0.,init).log_prob(test).mean()),fitted=float(-Normal(0.,fit).log_prob(test).mean()),
   oracle=float(-Normal(0.,sd).log_prob(test).mean())),full_covariance_kl_error=err,
  scope='Synthetic Gaussian observations with fixed P3 scales. Tests statistical recovery under the assumed factors, not real-motion calibration.')
 dump(HERE/'results/probability_recovery.json',out);print(json.dumps(out))
if __name__=='__main__':main()
