"""Known-geometry planted fixtures with recorded foot orientations."""
from common import *
from geometry_episode import design,solve,err
from models.foot_contact.geometry import foot_frame
from models.foot_contact.semantics import support_indices
import torch.nn.functional as F

@torch.no_grad()
def main():
 torch.set_num_threads(2);torch.manual_seed(20261227)
 post=baseline.models(torch.device('cpu'),generator=False);enc=post.geometry_encoder
 rows=read(HERE/'manifests/splits.json')['splits']['development']
 paths=dict(np.load(STORE/'contact_development.npz'))['paths'];stats=[]
 for i in range(0,len(rows),8):
  rr=rows[i:i+8];x,l,m,sd=baseline.tensors(rr,torch.device('cpu'));_,a,t,side=baseline.feet(x,l,m,sd)
  st=torch.tensor(paths[i:i+len(rr)]).reshape(-1,196);ll=l.repeat_interleave(2)
  mu=enc.anatomical_mean[side];ch=enc.anatomical_chol[side]
  truth=mu+(ch@torch.randn(len(a),6,1)).squeeze(-1)
  d,u,L,_=foot_frame(a,t);ids=support_indices(st)
  coef=truth.reshape(-1,3,2)[torch.arange(len(a))[:,None],ids]
  anchors=torch.randn(len(a),3,3)*.1
  anchor=anchors[torch.arange(len(a))[:,None],ids]
  planted=anchor+0-L*(coef[...,0:1]*d+coef[...,1:2]*u)
  noise=torch.randn_like(planted)*.002
  aa=planted+noise;tt=planted+L*d+noise
  A,b,f,test=design(aa,tt,st,ll)
  est=solve(A,b,f,mu,ch,.002)
  H=((A@ch[:,None])*f[...,None,None]/.002).reshape(len(a),-1,6)
  ev=torch.linalg.eigvalsh(H.transpose(1,2)@H).clamp_min(0)
  ok=(f.sum(1)>=2)&(test.sum(1)>=2)
  for j in range(len(rr)):
   sel=torch.where(ok[2*j:2*j+2])[0]+2*j
   if not len(sel):continue
   def avg(v):return float(v[sel].mean())
   stats.append(dict(source=rr[j]['source_id'],prior=avg((mu-truth).norm(dim=-1)),
    estimate=avg((est-truth).norm(dim=-1)),before=avg(err(A,b,test,mu)),after=avg(err(A,b,test,est)),
    effective_dims=avg((ev/(1+ev)).sum(-1)),top_snr=avg(ev[:,-1])))
 out=dict(n=len(stats),metrics={k:ci([r[k] for r in stats]) for k in ('prior','estimate','before','after','effective_dims','top_snr')},
  paired_error=ci([r['estimate']-r['prior'] for r in stats]),
  scope='Synthetic known geometry and planted supports, using recorded foot orientation and inferred state timing. Independent 2 mm common ankle/toe translation noise. This is excitation evidence, not real anatomical accuracy.')
 dump(STORE/'geometry_excitation_cases.json',stats);dump(HERE/'results/geometry_excitation.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
