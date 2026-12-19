"""Frozen geometry and contact posterior/prior validation."""
import sys,json,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from cv_stats import ci,sample_chain,path_stats
from models.foot_contact.geometry import support_point_positions,load_support_geometry,flat_ankle_to_toe_angle
from models.foot_contact.geometry_distributions import full_covariance_kl
from models.foot_contact.chain import chain_marginals,chain_log_partition_forward,path_log_prob
from models.foot_contact.semantics import classify_contact_transitions,STICK,SLIDE
from models.foot_contact.inference import SIDE_NAMES
import clip

def text_encoder(device):
 model,_=clip.load('ViT-B/32',device='cpu',jit=False)
 clip.model.convert_weights(model)
 return model.to(device).eval().requires_grad_(False)
def encode(model,caps,device):
 return model.encode_text(clip.tokenize(caps,truncate=True).to(device)).float()
def cpu(*xs):return [x.detach().cpu() for x in xs]
def nlist(x):return x.detach().cpu().tolist()
def scalar(x):return float(x.detach().cpu())
def prior_score(init,edge,paths,lengths):
 b,t=paths.shape;ix=torch.arange(b)
 ans=init[ix,paths[:,0]]
 for i in range(1,t):
  ans=ans+edge[ix,i-1,paths[:,i-1],paths[:,i]]*(lengths>i)
 return ans
def geom_valid(g):
 p=g.reshape(-1,3,2)
 return torch.isfinite(p).all((1,2))&(p[:,0,0]<p[:,1,0])&(p[:,1,0]<p[:,2,0])&(p[:,:,1]<0.3).all(1)
@torch.inference_mode()
def run(n,device):
 seed(SEED);rows=panel(n);post=models(device,generator=False)
 clipmodel=text_encoder(device)
 result=[];geo_rows=[];gen=torch.Generator().manual_seed(SEED+1)
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=tensors(rr,device);j,a,t,sides=feet(x,l,m,sd)
  fl=l.repeat_interleave(2);txt=encode(clipmodel,[r['caption'] for r in rr],device).repeat_interleave(2,0)
  qm,qc=post.geometry_encoder(a,t,fl,sides);pm,pc=post.geometry_population(txt,sides)
  qdraw=qm[None]+torch.einsum('bij,nbj->nbi',qc,torch.randn(16,*qm.shape,device=device))
  pdraw=pm[None]+torch.einsum('bij,nbj->nbi',pc,torch.randn(16,*pm.shape,device=device))
  kl=full_covariance_kl(qm,qc,pm,pc)
  delta=torch.linalg.solve_triangular(pc,(qm-pm).unsqueeze(-1),upper=False).squeeze(-1)
  meanpart=.5*delta.square().sum(-1)
  whiten=torch.linalg.solve_triangular(pc,(qdraw-pm).permute(1,2,0),upper=False)
  coverage=(whiten.square().sum(1)<=12.5916).float().mean(-1) # chi-square 6, 95%
  # Compare overlapping crops in the same world coordinate system.
  crop=[]
  for k in range(len(fl)):
   ln=int(fl[k]);lo=ln//4;hi=ln-lo
   means=[]
   for aa,bb in ((0,hi),(lo,ln)):
    u,_=post.geometry_encoder(a[k:k+1,aa:bb],t[k:k+1,aa:bb],torch.tensor([bb-aa],device=device),sides[k:k+1])
    means.append(u[0])
   crop.append(torch.linalg.vector_norm(torch.linalg.solve_triangular(pc[k],(means[0]-means[1])[:,None],upper=False)))
  # Transform the same feet. Yaw and horizontal translation should preserve anatomy.
  ang=.7;rot=a.new_tensor([[math.cos(ang),0,math.sin(ang)],[0,1,0],[-math.sin(ang),0,math.cos(ang)]])
  shift=a.new_tensor([2.,0.,-1.]);up=a.new_tensor([0.,.05,0.])
  mt,_=post.geometry_encoder(a@rot.T+shift,t@rot.T+shift,fl,sides)
  mg,_=post.geometry_encoder(a+up,t+up,fl,sides)
  frame,ell=post.compatibility(a,t,qm,fl)
  init,edge=post.contact_prior(txt,qm,sides,a.shape[1])
  _,edge_shift=post.contact_prior(txt.roll(2,0),qm,sides,a.shape[1])
  init_shift,_=post.contact_prior(txt.roll(2,0),qm,sides,a.shape[1])
  frame,ell,init,edge,init_shift,edge_shift,fl=cpu(frame,ell,init,edge,init_shift,edge_shift,fl)
  gamma,_=chain_marginals(init,frame,edge+ell,fl)
  ge,xi=__import__('models.foot_contact.chain',fromlist=['exact_edge_marginals']).exact_edge_marginals(init,frame,edge+ell,fl)
  paths=sample_chain(init,frame,edge+ell,fl,1,gen)[0]
  prior_paths=sample_chain(init,torch.zeros_like(frame),edge,fl,8,gen)
  pscore=prior_score(init,edge,paths,fl)/fl
  shscore=prior_score(init_shift,edge_shift,paths,fl)/fl
  logz=chain_log_partition_forward(init,frame,edge+ell,fl)
  # Expected likelihood factors under exact posterior, conditional on posterior mean geometry.
  for i,r in enumerate(rr):
   ix=slice(2*i,2*i+2);ln=int(l[i]);mask=torch.arange(frame.shape[1])[None,:]<fl[ix,None]
   eg=(ge[ix]*frame[ix]).sum(-1)[mask].mean()
   em=(xi[ix]*ell[ix]).sum((-1,-2))[:,:ln-1].mean()
   geo_rows.append(dict(id=r['source_id'],category=r['category'],raw_kl=scalar(kl[ix].mean()),
    kl_floor_contribution=scalar(torch.relu(kl[ix]-.1).mean()),mean_kl=scalar(meanpart[ix].mean()),
    covariance_kl=scalar((kl[ix]-meanpart[ix]).mean()),coverage95=scalar(coverage[ix].mean()),
    q_sd=scalar(qc[ix].square().sum(-1).sqrt().mean()),p_sd=scalar(pc[ix].square().sum(-1).sqrt().mean()),
    q_valid=scalar(geom_valid(qdraw[:,ix].reshape(-1,6)).float().mean()),
    p_valid=scalar(geom_valid(pdraw[:,ix].reshape(-1,6)).float().mean()),
    crop_mahal=scalar(torch.stack(crop[2*i:2*i+2]).mean()),
    rigid_mean_shift=scalar((mt[ix]-qm[ix]).norm(dim=-1).mean()),
    vertical_mean_shift=scalar((mg[ix]-qm[ix]).norm(dim=-1).mean())))
   result.append(dict(id=r['source_id'],category=r['category'],logz_per_frame=scalar((logz[ix]/fl[ix]).mean()),
    frame_expected=scalar(eg),edge_expected=scalar(em),entropy=scalar((-(ge[ix].clamp_min(1e-12).log()*ge[ix]).sum(-1))[mask].mean()),
    prior_logp=scalar(pscore[ix].mean()),shuffled_text_logp=scalar(shscore[ix].mean()),
    posterior=path_stats(paths[ix],ln),
    prior=[path_stats(p[ix],ln) for p in prior_paths]))
  print('components',start+len(rr),'/',len(rows),flush=True)
 dump(STORE/f'components_{n}.json',dict(geometry=geo_rows,contact=result))
 summary={k:ci([r[k] for r in geo_rows]) for k in geo_rows[0] if k not in ('id','category')}
 summary.update({k:ci([r[k] for r in result]) for k in ('logz_per_frame','frame_expected','edge_expected','entropy','prior_logp','shuffled_text_logp')})
 summary['text_prior_advantage']=ci([r['prior_logp']-r['shuffled_text_logp'] for r in result])
 dump(STORE/f'components_summary_{n}.json',summary)
 return summary
if __name__=='__main__':run(int(sys.argv[1]),seed_device())
