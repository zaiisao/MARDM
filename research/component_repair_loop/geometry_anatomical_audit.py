"""Compare anatomical, text-prior and motion-posterior distributions without fitting."""
from common import *
from models.foot_contact.geometry import load_support_geometry
from models.foot_contact.geometry_distributions import full_covariance_kl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2

def main():
 torch.set_num_threads(2);torch.manual_seed(2026122055)
 post=baseline.models(torch.device('cpu'),generator=False)
 enc=post.geometry_encoder;pop=post.geometry_population
 ref=load_support_geometry()
 mu=torch.tensor([ref[s]['mean'] for s in ('left','right')],dtype=torch.float32)
 cov=torch.tensor(np.array([ref[s]['covariance'] for s in ('left','right')]),dtype=torch.float32)
 regular=cov+1e-6*torch.eye(6)[None]
 ch=torch.linalg.cholesky(regular)
 checks={}
 for name,mod in [('posterior',enc),('prior',pop)]:
  checks[name]=dict(mean_max_error=float((mod.anatomical_mean-mu).abs().max()),
   covariance_max_error=float((mod.anatomical_chol@mod.anatomical_chol.transpose(-1,-2)-regular).abs().max()))
 import subprocess
 original=subprocess.check_output(['git','show','d73fa6f8a5e02d381a1ba758a462132763aace31:models/foot_contact/source/support_geometry.json'],cwd=ROOT)
 checks.update(json_sha256=sha(ROOT/'models/foot_contact/support_geometry.json'),
  original_cache_sha256=hashlib.sha256(original).hexdigest(),regularization_variance=1e-6,
  original_mesh_extraction_repeated=False)
 assert checks['json_sha256']==checks['original_cache_sha256']
 assert max(v['covariance_max_error'] for v in checks.values() if isinstance(v,dict))<1e-8
 z=dict(np.load(STORE/'geometry_development.npz'))
 side=torch.tensor(z['side']).long();qm=torch.tensor(z['qm']);qc=torch.tensor(z['qc'])
 pm=torch.tensor(z['pm']);pc=torch.tensor(z['pc']);text=torch.tensor(z['text'])
 am=mu[side];ac=ch[side];eps=torch.randn(128,len(side),6)
 def covar(c):return c@c.transpose(-1,-2)
 def info(m,c):
  cv=covar(c);sd=cv.diagonal(dim1=-2,dim2=-1).sqrt()
  corr=cv/(sd[...,None]*sd[:,None,:])
  samples=m[None]+torch.einsum('bij,nbj->nbi',c,eps)
  points=samples.reshape(128,len(side),3,2)
  invalid=(~torch.isfinite(points).all((-1,-2)))|(points[:,:,0,0]>=points[:,:,1,0])|(points[:,:,1,0]>=points[:,:,2,0])|(points[:,:,:,1].abs().amax(-1)>.8)
  def coverage(target,tc,center,cc):
   draws=target[None]+torch.einsum('bij,nbj->nbi',tc,eps)
   white=torch.linalg.solve_triangular(cc,(draws-center).permute(1,2,0),upper=False)
   return (white.square().sum(1)<=chi2.ppf(.95,6)).float().mean(1)
  kl=full_covariance_kl(m,c,am,ac)
  mk=.5*torch.linalg.solve_triangular(ac,(m-am)[...,None],upper=False).square().sum((1,2))
  cover=coverage(am,ac,m,c);reverse=coverage(m,c,am,ac)
  result={}
  for s,name in enumerate(('left','right')):
   ix=side==s
   result[name]=dict(mean=m[ix].mean(0).tolist(),mean_sd=sd[ix].mean(0).tolist(),
    between_mean_sd=m[ix].std(0).tolist(),mean_correlation=corr[ix].mean(0).tolist(),
    kl_to_anatomy=ci(kl[ix].numpy()),mean_kl=ci(mk[ix].numpy()),
    covariance_kl=ci((kl-mk)[ix].numpy()),
    anatomy_in_model_coverage=ci(cover[ix].numpy()),model_in_anatomy_coverage=ci(reverse[ix].numpy()),
    invalid_frequency=ci(invalid[:,ix].float().mean(0).numpy()))
  return result
 out=dict(checks=checks,n_sources=len(side)//2,parameter_order=['heel_along','heel_up','pad_along','pad_up','tip_along','tip_up'],
  units='ankle-to-toe length multiples',anatomical_mean=mu.tolist(),anatomical_sd=regular.diagonal(dim1=-2,dim2=-1).sqrt().tolist(),
  anatomical_correlation=(regular/(regular.diagonal(dim1=-2,dim2=-1).sqrt()[...,None]*regular.diagonal(dim1=-2,dim2=-1).sqrt()[:,None,:])).tolist(),
  distributions={k:info(m,c) for k,m,c in [('anatomy',am,ac),('text_prior',pm,pc),('motion_posterior',qm,qc)]})
 # Proper cross entropy of posterior draws under each candidate, not anatomical truth.
 with torch.no_grad():
  shuffled=text.reshape(-1,2,text.shape[-1]).roll(1,0).reshape_as(text)
  sm,sc=pop(shuffled,side)
 def cross(m,c):
  return -full_covariance_kl(qm,qc,m,c).reshape(-1,2).mean(1).numpy()
 out['text_vs_fixed_posterior_agreement']=dict(text_minus_anatomy=ci(cross(pm,pc)-cross(am,ac)),
  text_minus_shuffled=ci(cross(pm,pc)-cross(sm,sc)))
 out['scope']='Cached held-out development geometry. Anatomy is the original 1000-shape SMPL cache, not real-subject truth. Invalid screen checks finite ordered points and |up| <= 0.8 foot lengths.'
 fig,axes=plt.subplots(2,6,figsize=(17,5),sharey='row')
 for s in range(2):
  ix=side==s
  for j in range(6):
   ax=axes[s,j]
   for name,m,c in [('SMPL',am,ac),('text prior',pm,pc),('motion posterior',qm,qc)]:
    draws=m[None]+torch.einsum('bij,nbj->nbi',c,eps)
    ax.hist(draws[:,ix,j].reshape(-1).numpy(),bins=60,density=True,histtype='step',label=name)
   ax.set_title(('L ' if s==0 else 'R ')+out['parameter_order'][j])
 axes[0,0].legend(fontsize=7);fig.tight_layout()
 dest=HERE/'figures/geometry_anatomical_distributions.png';dest.parent.mkdir(exist_ok=True);fig.savefig(dest,dpi=120);plt.close(fig)
 dump(HERE/'results/geometry_anatomical_audit.json',out)
 print(json.dumps(checks),json.dumps(out['text_vs_fixed_posterior_agreement']),flush=True)
if __name__=='__main__':main()
