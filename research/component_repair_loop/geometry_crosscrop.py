"""Test whether inferred effective geometry predicts unseen parts of the same motion."""
from common import *
from models.foot_contact.geometry import support_point_positions,foot_frame,flat_ankle_to_toe_angle
from models.foot_contact.semantics import support_indices,classify_contact_transitions
from torch.distributions import Normal

def score(post,a,t,g,st,l):
 b,T=st.shape;pts=support_point_positions(a,t,g)
 ids=support_indices(st)[...,None,None].expand(-1,-1,1,3)
 h=pts.gather(2,ids).squeeze(2)[...,1]
 _,_,_,pitch=foot_frame(a,t);pitch=pitch.squeeze(-1)
 sc=post.scales();time=torch.arange(T,device=a.device)[None]
 valid=time<l[:,None];flat=(st==1)|(st==2)
 hm=torch.where(st==0,sc['air_height_mean'],0.)
 hs=torch.where(st==0,sc['air_height_sd'],sc['contact_height_sd'])
 hp=Normal(hm,hs).log_prob(h)
 pm=torch.where(flat,flat_ankle_to_toe_angle(g)[:,None],sc['other_pitch_mean'])
 ps=torch.where(flat,sc['flat_pitch_sd'],sc['other_pitch_sd'])
 pp=Normal(pm,ps).log_prob(pitch)
 dest=support_indices(st[:,1:])[...,None,None].expand(-1,-1,1,3)
 vel=(pts[:,1:].gather(2,dest)-pts[:,:-1].gather(2,dest)).squeeze(2)[...,[0,2]]*20
 tc=classify_contact_transitions(st[:,:-1],st[:,1:])
 vs=torch.where(tc==0,sc['stick_speed_sd'],torch.where(tc==1,sc['slide_speed_sd'],sc['free_speed_sd']))
 vp=Normal(torch.zeros_like(vel),vs[...,None]).log_prob(vel).sum(-1)
 vm=valid[:,1:]
 def avg(x,mask):return (x*mask).sum(1)/mask.sum(1).clamp_min(1)
 return dict(height=avg(hp,valid),pitch=avg(pp,valid),velocity=avg(vp,vm),
  total=( (hp+pp)*valid).sum(1)/(2*l-1)+(vp*vm).sum(1)/(2*l-1))

@torch.inference_mode()
def main():
 d=device();post=baseline.models(d,generator=False);enc=post.geometry_encoder
 rows=read(HERE/'manifests/splits.json')['splits']['development']
 paths=torch.tensor(np.load(STORE/'contact_development.npz')['paths'],device=d).long()
 records=[]
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  text=post.geometry_population
  from diagnostics.components import text_encoder,encode
  if start==0:clip=text_encoder(d)
  txt=encode(clip,[r['caption'] for r in rr],d).repeat_interleave(2,0)
  pm,_=text(txt,side);am=enc.anatomical_mean[side];fl=l.repeat_interleave(2)
  st=paths[start:start+len(rr)].reshape(-1,196)
  full,_=enc(a,t,fl,side)
  # Both test halves retain the original world coordinates.
  idx=torch.arange(196,device=d)[None].expand(len(fl),-1)
  half=(fl//2).clamp_min(2)
  def crop(v,offset,n):
   ix=(idx+offset[:,None]).clamp_max(195)
   return v.gather(1,ix[...,None].expand(-1,-1,3))
  zero=torch.zeros_like(fl);tail=half
  a1=crop(a,zero,half);t1=crop(t,zero,half)
  a2=crop(a,tail,fl-half);t2=crop(t,tail,fl-half)
  q1,_=enc(a1,t1,half,side);q2,_=enc(a2,t2,fl-half,side)
  # Score the opposite half; paths and geometry candidates are held fixed across comparisons.
  ix=(idx+tail[:,None]).clamp_max(195)
  s2=st.gather(1,ix)
  vals={}
  for label,g1,g2 in [('anatomy',am,am),('text_prior',pm,pm),('crossfit',q2,q1),('full_posterior',full,full)]:
   v1=score(post,a1,t1,g1,st,half);v2=score(post,a2,t2,g2,s2,fl-half)
   vals[label]={k:(v1[k]+v2[k])/2 for k in v1}
  dist=torch.linalg.solve_triangular(enc.anatomical_chol[side],(q1-q2)[...,None],upper=False).squeeze(-1).norm(dim=-1)
  for i,r in enumerate(rr):
   sl=slice(2*i,2*i+2)
   records.append(dict(id=r['source_id'],crop_disagreement=float(dist[sl].mean()),
    **{label:{k:float(v[sl].mean()) for k,v in vs.items()} for label,vs in vals.items()}))
 out=dict(n=len(records),crop_disagreement=ci([r['crop_disagreement'] for r in records]),
  levels={label:{k:ci([r[label][k] for r in records]) for k in records[0][label]} for label in ('anatomy','text_prior','crossfit','full_posterior')},
  paired={label:{k:ci([r[label][k]-r['anatomy'][k] for r in records]) for k in records[0][label]} for label in ('text_prior','crossfit','full_posterior')},
  scope='Physical log-factor scores on disjoint temporal halves, nats per observation. Crossfit infers geometry from the opposite half. Full posterior sees both halves and is optimistic. Fixed paths inferred from full motion are model-derived. These are effective-geometry compatibility scores, not anatomical truth.')
 dump(STORE/'geometry_crosscrop_cases.json',records);dump(HERE/'results/geometry_crosscrop.json',out);print(json.dumps(out['paired']),flush=True)
if __name__=='__main__':main()
