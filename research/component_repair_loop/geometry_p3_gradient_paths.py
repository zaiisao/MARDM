"""Separate geometry-gradient paths in the label-free P3 adaptation objective."""
from common import *
from models.foot_contact.geometry_distributions import full_covariance_kl
from models.foot_contact.chain import chain_log_partition_forward
from diagnostics.components import text_encoder,encode

@torch.enable_grad()
def main():
 torch.set_num_threads(2);d=device();torch.manual_seed(2026123241)
 post=baseline.models(d,generator=False).eval().requires_grad_(False);enc=post.geometry_encoder
 clip=text_encoder(d);rows=read(HERE/'manifests/splits.json')['splits']['development'][:24];results=[]
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  with torch.no_grad():
   qm,qc=enc(a,t,fl,side);am=enc.anatomical_mean[side]
   txt=encode(clip,[r['caption'] for r in rr],d).repeat_interleave(2,0)
   pm,pc=post.geometry_population(txt,side);eps=torch.randn(4,len(fl),6,device=d)
  for label,center in [('posterior',qm),('anatomy',am)]:
   mu=center.detach().requires_grad_(True);direction=am-qm;terms={k:[] for k in ('full','measurement','prior')}
   for e in eps:
    g=mu+(qc@e[...,None]).squeeze(-1)
    frame,edge_ll=post.compatibility(a,t,g,fl)
    init,edge=post.contact_prior(txt,g,side,196)
    fd,ld=post.compatibility(a,t,g.detach(),fl)
    idet,edet=post.contact_prior(txt,g.detach(),side,196)
    terms['full'].append(-chain_log_partition_forward(init,frame,edge+edge_ll,fl))
    terms['measurement'].append(-chain_log_partition_forward(idet,frame,edet+edge_ll,fl))
    terms['prior'].append(-chain_log_partition_forward(init,fd,edge+ld,fl))
   vals={}
   for key,ls in terms.items():
    loss=torch.stack(ls).mean(0);grad=torch.autograd.grad(loss.sum(),mu,retain_graph=True)[0]
    vals[key]=((grad*direction).sum(-1).detach(),loss.detach(),grad.detach())
   kl=full_covariance_kl(mu,qc,pm,pc);kg=torch.autograd.grad(kl.sum(),mu)[0]
   vals['kl']=((kg*direction).sum(-1).detach(),kl.detach(),kg.detach())
   vals['sum_error']=((vals['full'][2]-vals['measurement'][2]-vals['prior'][2]).norm(dim=-1),None,None)
   for i,r in enumerate(rr):
    sl=slice(2*i,2*i+2)
    if label=='posterior':results.append(dict(id=r['source_id']))
    for k,(dr,loss,_) in vals.items():
     results[start+i].setdefault(label,{})[k]=dict(derivative=float(dr[sl].mean()),loss=float(loss[sl].mean()) if loss is not None else None)
 out={}
 for label in ('posterior','anatomy'):
  out[label]={k:dict(derivative=ci([r[label][k]['derivative'] for r in results]),
   loss=ci([r[label][k]['loss'] for r in results]) if k!='sum_error' else None) for k in ('full','measurement','prior','kl','sum_error')}
 out['scope']='P3 label-free stage 2 has omega_weak=0. Direction is anatomical mean minus posterior mean, q covariance fixed. Current posterior.py differentiates both measurement and prior paths. P3 config records stop-gradient in B; source provenance does not establish that the historical run used this exact code. The prior-only path implements the documented detached-measurement variant.'
 dump(HERE/'results/geometry_p3_gradient_paths.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
