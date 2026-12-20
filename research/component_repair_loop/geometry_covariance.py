"""Moment-match the prior's relative covariance to frozen posterior targets.

The accepted mean remains fixed. Ridge leave-one-out residuals reduce the
in-sample optimism of estimating covariance after fitting that mean.
"""
from common import *
from repairs.geometry_mean import features,corrected_mean
from models.foot_contact.geometry_distributions import full_covariance_kl
from models.foot_contact.chain import chain_log_partition_forward
import argparse
def fit():
 z=dict(np.load(STORE/'geometry_train.npz'));post=baseline.models(torch.device('cpu'),generator=False)
 w=torch.load(STORE/'geometry_mean_adapter.pt',weights_only=True)
 txt,side,qm,qc,pm,pc=(torch.tensor(z[k]) for k in ('text','side','qm','qc','pm','pc'))
 pred=corrected_mean(txt,side,pm,w);x=features(txt);cov=[]
 for s in range(2):
  ix=side==s;xx=x[ix];pen=torch.eye(xx.shape[-1]);pen[-1,-1]=0
  leverage=((xx@torch.linalg.inv(xx.T@xx+pen))*xx).sum(-1)
  residual=(qm[ix]-pred[ix])/(1-leverage[:,None]).clamp_min(1e-5)
  err=torch.linalg.solve_triangular(pc[ix],residual[...,None],upper=False)
  q=torch.linalg.solve_triangular(pc[ix],qc[ix],upper=False)
  C=(q@q.transpose(-1,-2)+err@err.transpose(-1,-2)).mean(0)
  cov.append(torch.linalg.cholesky(C+1e-5*torch.eye(6)))
 out=torch.stack(cov);torch.save(out,STORE/'geometry_covariance_adapter.pt')
 dump(STORE/'geometry_cov_fit.json',dict(method='relative covariance moment matching with ridge LOO mean residual',
  sha256=sha(STORE/'geometry_covariance_adapter.pt'),relative_cholesky=out.tolist()))
def evaluate(split):
 d=device();post=baseline.models(d,generator=False)
 z=dict(np.load(STORE/f'geometry_{split}.npz'));rows=read(HERE/'manifests/splits.json')['splits'][split]
 w=torch.load(STORE/'geometry_mean_adapter.pt',map_location=d,weights_only=True)
 C=torch.load(STORE/'geometry_covariance_adapter.pt',map_location=d,weights_only=True)
 rng=torch.Generator(device=d).manual_seed(2026122002);records=[]
 with torch.inference_mode():
  for start in range(0,len(rows),4):
   ix=slice(2*start,2*min(start+4,len(rows)));t={k:torch.tensor(v[ix],device=d) for k,v in z.items()}
   qm,qc,pm,pc,txt,side=(t[k] for k in ('qm','qc','pm','pc','text','side'))
   mu=corrected_mean(txt,side,pm,w);pc2=pc@C[side]
   eps=torch.randn(32,len(side),6,device=d,generator=rng);qdraw=qm+torch.einsum('bij,nbj->nbi',qc,eps)
   peps=torch.randn(4,len(side),6,device=d,generator=rng)
   rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,toe,si=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
   out={}
   for label,ch in [('baseline',pc),('repair',pc2)]:
    white=torch.linalg.solve_triangular(ch,(qdraw-mu).permute(1,2,0),upper=False)
    gs=mu+torch.einsum('bij,nbj->nbi',ch,peps);p=gs.reshape(4,-1,3,2)
    valid=torch.isfinite(p).all((-1,-2))&(p[:,:,0,0]<p[:,:,1,0])&(p[:,:,1,0]<p[:,:,2,0])&(p[:,:,:,1]<.3).all(-1)
    zs=[]
    for g in gs:
     frame,edge=post.compatibility(a,toe,g,fl);ini,tr=post.contact_prior(txt,g,si,a.shape[1])
     zs.append(chain_log_partition_forward(ini,frame,tr+edge,fl)/fl)
    out[label]=dict(kl=full_covariance_kl(qm,qc,mu,ch),coverage=(white.square().sum(1)<=12.5916).float().mean(-1),
      invalid=(~valid).float().mean(0),logz=torch.stack(zs).mean(0))
   for j,r in enumerate(rr):
    records.append(dict(id=r['source_id'],**{k:{m:float(v[2*j:2*j+2].mean()) for m,v in vals.items()} for k,vals in out.items()}))
 result=dict(split=split,n=len(records),metrics={k:{m:ci([r[k][m] for r in records]) for m in records[0][k]} for k in ('baseline','repair')},
  paired={m:ci([r['repair'][m]-r['baseline'][m] for r in records]) for m in records[0]['baseline']})
 dump(STORE/f'geometry_cov_{split}_cases.json',records);dump(HERE/f'results/geometry_cov_{split}.json',result)
 print(json.dumps(result['paired']),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','development','confirmation_B']);a=p.parse_args()
 if a.stage=='fit':fit()
 else:evaluate(a.stage)
if __name__=='__main__':main()
