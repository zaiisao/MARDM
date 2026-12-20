"""Attribute geometry mean drift to the frozen P3 objective factors."""
from common import *
from models.foot_contact.geometry_distributions import full_covariance_kl
from models.foot_contact.posterior import weak_contact_states
from models.foot_contact.chain import chain_log_partition_forward
from diagnostics.components import text_encoder,encode

@torch.enable_grad()
def main():
 torch.set_num_threads(2);d=device();torch.manual_seed(2026123240)
 post=baseline.models(d,generator=False).eval().requires_grad_(False);enc=post.geometry_encoder
 clip=text_encoder(d);rows=read(HERE/'manifests/splits.json')['splits']['development'][:24]
 results=[]
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  with torch.no_grad():
   qm,qc=enc(a,t,fl,side);am=enc.anatomical_mean[side];ac=enc.anatomical_chol[side]
   txt=encode(clip,[r['caption'] for r in rr],d).repeat_interleave(2,0)
   pm,pc=post.geometry_population(txt,side)
   weak=weak_contact_states(a,t,fl,am)
   eps=torch.randn(4,len(fl),6,device=d)
  # The same covariance and noise are used at each mean location.
  for label,center in [('posterior',qm),('anatomy',am),('prior',pm)]:
   mu=center.detach().requires_grad_(True)
   zz=[];ww=[]
   for e in eps:
    g=mu+(qc@e[...,None]).squeeze(-1)
    frame,ell=post.compatibility(a,t,g,fl)
    init,edge=post.contact_prior(txt,g,side,196)
    logz=chain_log_partition_forward(init,frame,edge+ell,fl)
    score=post.path_log_prob(init,edge,frame,ell,weak,fl)
    zz.append(-logz);ww.append(10*(-score+logz))
   terms=dict(neg_logz=torch.stack(zz).mean(0),weighted_weak=torch.stack(ww).mean(0),
    geometry_kl=full_covariance_kl(mu,qc,pm,pc))
   direction=am-qm
   vals={}
   for key,term in terms.items():
    grad=torch.autograd.grad(term.sum(),mu,retain_graph=True)[0]
    vals[key]=dict(loss=term.detach(),derivative=(grad*direction).sum(-1).detach())
   for i,r in enumerate(rr):
    sl=slice(2*i,2*i+2)
    if label=='posterior':results.append(dict(id=r['source_id']))
    for k,v in vals.items():
     results[start+i].setdefault(label,{})[k]={s:float(tensor[sl].mean()) for s,tensor in v.items()}
 out={}
 for loc in ('posterior','anatomy','prior'):
  out[loc]={k:{v:ci([r[loc][k][v] for r in results]) for v in ('loss','derivative')}
    for k in ('neg_logz','weighted_weak','geometry_kl')}
 out['scope']='24 development sources, four common geometry noise draws, q covariance fixed. Derivative is along anatomy mean minus posterior mean at each location. Weak paths use the production anatomical-mean heuristic; weight 10 follows the standalone default. This is local objective attribution, not proof of the training trajectory.'
 dump(HERE/'results/geometry_objective_attribution.json',out);dump(STORE/'geometry_objective_attribution_cases.json',results)
 print(json.dumps(out),flush=True)
if __name__=='__main__':main()
