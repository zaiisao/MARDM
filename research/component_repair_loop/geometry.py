"""Extract frozen supervision, fit one mean correction, and evaluate scoped gates."""
from common import *
from repairs.geometry_mean import features,corrected_mean
from models.foot_contact.geometry_distributions import full_covariance_kl
from models.foot_contact.chain import chain_log_partition_forward
from diagnostics.components import text_encoder,encode
import argparse
def rows_for(split):
 if split=='historical':return baseline.panel(24)
 return read(HERE/'manifests/splits.json')['splits'][split]
def extract(split):
 path=STORE/f'geometry_{split}.npz'
 if path.exists():return
 d=device();post=baseline.models(d,generator=False);clip=text_encoder(d)
 rows=rows_for(split);out={k:[] for k in ('qm','qc','pm','pc','text','side')}
 with torch.inference_mode():
  for start in range(0,len(rows),8):
   rr=rows[start:start+8];x,l,m,s=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,s)
   txt=encode(clip,[r['caption'] for r in rr],d).repeat_interleave(2,0)
   qm,qc=post.geometry_encoder(a,t,l.repeat_interleave(2),side)
   pm,pc=post.geometry_population(txt,side)
   for k,v in zip(out,(qm,qc,pm,pc,txt,side)):out[k].append(v.cpu().numpy())
   if start%256==0:print(split,start,'/',len(rows),flush=True)
 STORE.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(path,**{k:np.concatenate(v) for k,v in out.items()})
def fit():
 path=STORE/'geometry_train.npz'
 with np.load(path) as z:
  text=torch.tensor(z['text']);side=torch.tensor(z['side']);target=torch.tensor(z['qm']-z['pm'])
 post=baseline.models(torch.device('cpu'),generator=False)
 chol=post.geometry_encoder.anatomical_chol[side]
 # Anatomical units condition the regression; one fixed ridge penalty, intercept unpenalized.
 y=torch.linalg.solve_triangular(chol,target[...,None],upper=False).squeeze(-1)
 x=features(text);weights=[]
 for s in range(2):
  xx=x[side==s];yy=y[side==s]
  penalty=torch.eye(xx.shape[-1]);penalty[-1,-1]=0
  w=torch.linalg.solve(xx.T@xx+penalty,xx.T@yy)
  weights.append(w@post.geometry_encoder.anatomical_chol[s].T)
 w=torch.stack(weights);torch.save(w,STORE/'geometry_mean_adapter.pt')
 dump(STORE/'geometry_fit.json',dict(method='side-specific anatomical-whitened ridge residual mean',
  ridge=1.,covariance='unchanged original prior',train_sources=len(text)//2,
  checkpoint_sha256=sha(STORE/'geometry_mean_adapter.pt'),posterior_sha256=sha(baseline.P3)))
def evaluate(split):
 d=device();post=baseline.models(d,generator=False);clip=text_encoder(d)
 z=dict(np.load(STORE/f'geometry_{split}.npz'));rows=rows_for(split)
 w=torch.load(STORE/'geometry_mean_adapter.pt',map_location=d,weights_only=True)
 rng=torch.Generator(device=d).manual_seed(2026122002);records=[]
 with torch.inference_mode():
  for start in range(0,len(rows),4):
   ix=slice(2*start,2*min(start+4,len(rows)));t={k:torch.tensor(v[ix],device=d) for k,v in z.items()}
   qm,qc,pm,pc,txt,side=(t[k] for k in ('qm','qc','pm','pc','text','side'))
   new=corrected_mean(txt,side,pm,w)
   # Shared random numbers for posterior coverage and prior physical compatibility.
   eps=torch.randn(32,len(side),6,device=d,generator=rng)
   qdraw=qm[None]+torch.einsum('bij,nbj->nbi',qc,eps)
   prior_eps=torch.randn(4,len(side),6,device=d,generator=rng)
   rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,toe,si=baseline.feet(x,l,m,sd)
   fl=l.repeat_interleave(2)
   metrics={}
   for label,mu in [('baseline',pm),('repair',new)]:
    kl=full_covariance_kl(qm,qc,mu,pc)
    whiten=torch.linalg.solve_triangular(pc,(qdraw-mu).permute(1,2,0),upper=False)
    coverage=(whiten.square().sum(1)<=12.5916).float().mean(-1)
    gs=mu[None]+torch.einsum('bij,nbj->nbi',pc,prior_eps)
    p=gs.reshape(4,-1,3,2)
    valid=torch.isfinite(p).all((-1,-2))&(p[:,:,0,0]<p[:,:,1,0])&(p[:,:,1,0]<p[:,:,2,0])&(p[:,:,:,1]<.3).all(-1)
    logz=[]
    for g in gs:
     frame,edge=post.compatibility(a,toe,g,fl);ini,trans=post.contact_prior(txt,g,si,a.shape[1])
     logz.append(chain_log_partition_forward(ini,frame,trans+edge,fl)/fl)
    metrics[label]=dict(kl=kl,coverage=coverage,invalid=(~valid).float().mean(0),
      logz=torch.stack(logz).mean(0),mean_kl=.5*torch.linalg.solve_triangular(pc,(qm-mu)[...,None],upper=False).square().sum((1,2)))
   for j,r in enumerate(rr):
    records.append(dict(id=r['source_id'],**{label:{k:float(v[2*j:2*j+2].mean()) for k,v in ms.items()}
     for label,ms in metrics.items()}))
 out=dict(split=split,n=len(records),metrics={label:{k:ci([r[label][k] for r in records]) for k in records[0][label]} for label in ('baseline','repair')},
  paired={k:ci([r['repair'][k]-r['baseline'][k] for r in records]) for k in records[0]['baseline']})
 dump(STORE/f'geometry_{split}_cases.json',records);dump(HERE/f'results/geometry_{split}.json',out)
 print(split,json.dumps(out['paired']),flush=True)
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','fit','development','confirmation_A','historical']);p.add_argument('--split',default='train');a=p.parse_args()
 if a.stage=='extract':extract(a.split)
 elif a.stage=='fit':fit()
 else:evaluate(a.stage)
if __name__=='__main__':main()
