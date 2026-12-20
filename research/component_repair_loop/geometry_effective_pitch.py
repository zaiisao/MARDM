"""Test whether cross-crop geometry gains reduce to an effective pitch estimate."""
from common import *
from models.foot_contact.geometry import foot_frame,flat_ankle_to_toe_angle
from torch.distributions import Normal

@torch.inference_mode()
def main():
 d=device();post=baseline.models(d,generator=False);enc=post.geometry_encoder
 rows=read(HERE/'manifests/splits.json')['splits']['development']
 paths=torch.tensor(np.load(STORE/'contact_development.npz')['paths'],device=d).long()
 sc=post.scales();records=[]
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  fl=l.repeat_interleave(2);st=paths[start:start+len(rr)].reshape(-1,196)
  time=torch.arange(196,device=d)[None].expand(len(fl),-1);half=fl//2
  ix=(time+half[:,None]).clamp_max(195)
  def tail(v):return v.gather(1,ix[...,None].expand(-1,-1,3))
  a2=tail(a);t2=tail(t);s2=st.gather(1,ix)
  q1,_=enc(a,t,half,side);q2,_=enc(a2,t2,fl-half,side)
  _,_,_,p1=foot_frame(a,t);_,_,_,p2=foot_frame(a2,t2)
  p1=p1.squeeze(-1);p2=p2.squeeze(-1)
  flat=lambda s:(s==1)|(s==2)
  f1=flat(st)&(time<half[:,None]);f2=flat(s2)&(time<(fl-half)[:,None])
  def mean(p,mask,fallback):
   n=mask.sum(1)
   return torch.where(n>0,(p*mask).sum(1)/n.clamp_min(1),fallback)
  am=flat_ankle_to_toe_angle(enc.anatomical_mean[side])
  e1=mean(p1,f1,am);e2=mean(p2,f2,am)
  qang1=flat_ankle_to_toe_angle(q1);qang2=flat_ankle_to_toe_angle(q2)
  levels={}
  for name,v1,v2 in [('anatomy',am,am),('posterior',qang2,qang1),('crop_mean',e2,e1)]:
   # Only evaluate directions with observed flat frames in both halves.
   n=f1.sum(1)+f2.sum(1)
   err=((p1-v1[:,None]).square()*f1).sum(1)+((p2-v2[:,None]).square()*f2).sum(1)
   mse=err/n.clamp_min(1)
   levels[name]=dict(rmse=mse.sqrt(),nll=.5*mse/sc['flat_pitch_sd'].square()+torch.log(sc['flat_pitch_sd']*(2*torch.pi)**.5))
  for i,r in enumerate(rr):
   sl=slice(2*i,2*i+2);ok=(f1[sl].sum(1)>0)&(f2[sl].sum(1)>0)
   if not ok.any():continue
   records.append(dict(id=r['source_id'],**{name:{k:float(v[sl][ok].mean()) for k,v in z.items()} for name,z in levels.items()}))
 out=dict(n=len(records),levels={n:{k:ci([r[n][k] for r in records]) for k in records[0][n]} for n in ('anatomy','posterior','crop_mean')},
  paired={a+'-minus-'+b:{k:ci([r[a][k]-r[b][k] for r in records]) for k in records[0][a]}
   for a,b in [('posterior','anatomy'),('crop_mean','anatomy'),('posterior','crop_mean')]},
  scope='Cross-crop prediction of flat-state pitch only. The analytic comparator estimates one effective angle on the opposite half; it makes no anatomical claim. Full-motion inferred states are shared.')
 dump(HERE/'results/geometry_effective_pitch.json',out);print(json.dumps(out['paired']),flush=True)
if __name__=='__main__':main()
