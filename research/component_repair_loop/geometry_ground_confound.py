"""Separate ground-reference fitting from geometry estimation across temporal crops."""
from common import *
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices

@torch.inference_mode()
def main():
 d=device();post=baseline.models(d,generator=False);enc=post.geometry_encoder;sc=post.scales()
 rows=read(HERE/'manifests/splits.json')['splits']['development']
 paths=torch.tensor(np.load(STORE/'contact_development.npz')['paths'],device=d).long()
 records=[]
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  fl=l.repeat_interleave(2);st=paths[start:start+len(rr)].reshape(-1,196)
  idx=torch.arange(196,device=d)[None].expand(len(fl),-1);half=fl//2
  ix=(idx+half[:,None]).clamp_max(195)
  def tail(v):return v.gather(1,ix[...,None].expand(-1,-1,3))
  a2=tail(a);t2=tail(t);s2=st.gather(1,ix)
  q1,_=enc(a,t,half,side);q2,_=enc(a2,t2,fl-half,side)
  anat=enc.anatomical_mean[side]
  def height(aa,tt,ss,g):
   pts=support_point_positions(aa,tt,g)
   return pts.gather(2,support_indices(ss)[...,None,None].expand(-1,-1,1,3)).squeeze(2)[...,1]
  def residual(aa,tt,ss,g,n):
   h=height(aa,tt,ss,g);air=ss==0;valid=idx<n[:,None]
   target=torch.where(air,sc['air_height_mean'],0.)
   sig=torch.where(air,sc['air_height_sd'],sc['contact_height_sd'])
   return h-target,sig,valid,~air
  r1,s1,v1,c1=residual(a,t,st,anat,half)
  r2,s2d,v2,c2=residual(a2,t2,s2,anat,fl-half)
  def offset(r,s,v):
   w=v/s.square()
   return (w*r).sum(1)/w.sum(1).clamp_min(1e-8)
  off1=offset(r1,s1,v1);off2=offset(r2,s2d,v2)
  qres1,_,_,_=residual(a,t,st,q2,half)
  qres2,_,_,_=residual(a2,t2,s2,q1,fl-half)
  def evaluate(r,s,v,c):
   n=v.sum(1).clamp_min(1);nc=(v&c).sum(1).clamp_min(1)
   return dict(nll=((.5*(r/s).square()+torch.log(s*(2*torch.pi)**.5))*v).sum(1)/n,
    contact_rmse=((r.square()*(v&c)).sum(1)/nc).sqrt())
  lev={}
  for name,ra,rb in [('anatomy',r1,r2),('ground_offset',r1-off2[:,None],r2-off1[:,None]),('crossfit_posterior',qres1,qres2)]:
   e1=evaluate(ra,s1,v1,c1);e2=evaluate(rb,s2d,v2,c2)
   lev[name]={k:(e1[k]+e2[k])/2 for k in e1}
  for i,r in enumerate(rr):
   sl=slice(2*i,2*i+2)
   records.append(dict(id=r['source_id'],offset_m=float(((off1[sl].abs()+off2[sl].abs())/2).mean()),
    **{name:{k:float(v[sl].mean()) for k,v in vals.items()} for name,vals in lev.items()}))
 out=dict(n=len(records),absolute_offset_m=ci([r['offset_m'] for r in records]),
  levels={n:{k:ci([r[n][k] for r in records]) for k in records[0][n]} for n in ('anatomy','ground_offset','crossfit_posterior')},
  paired={a+'-minus-'+b:{k:ci([r[a][k]-r[b][k] for r in records]) for k in records[0][a]}
   for a,b in [('ground_offset','anatomy'),('crossfit_posterior','anatomy'),('crossfit_posterior','ground_offset')]},
  scope='Fixed anatomical geometry with one scalar ground offset fit by Gaussian height likelihood on the opposite temporal half. Offset is a diagnostic nuisance, not a learned ground truth. Fixed full-motion model-derived states; no change to physical tolerances.')
 dump(STORE/'geometry_ground_confound_cases.json',records)
 dump(HERE/'results/geometry_ground_confound.json',out);print(json.dumps(out['paired']),flush=True)
if __name__=='__main__':main()
