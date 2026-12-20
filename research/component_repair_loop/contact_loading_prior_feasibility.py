"""Measure recorded-motion compatibility of sampled loading-prior plans."""
from common import *
from repairs.contact_loading_prior import load_weights,loading_bias,sample_paths
from contact_loading_prior_native import category
from cv_stats import sample_chain
from physical import observations
from diagnostics.motion_metrics import metrics

@torch.inference_mode()
def main():
 d=device();model,post,_=baseline.models(d,'P0')
 rows=read(HERE/'manifests/splits.json')['splits']['development']
 rrall=[dict(r,category=category(r['caption']),frames=40) for r in rows
         if r['frames']>=40 and category(r['caption']) is not None][:24]
 sc=read(baseline.STORE/'scales_64.json');w=load_weights(d);out=[]
 for start in range(0,len(rrall),4):
  rr=rrall[start:start+4];x,l,m,sd=baseline.tensors(rr,d)
  _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  g,_=post.geometry_encoder(a,t,fl,side);gc=g.reshape(-1,2,6)
  txt=model.encode_text([r['caption'] for r in rr]).repeat_interleave(2,0)
  ini,ed=post.contact_prior(txt,g,side,40)
  ini=ini.reshape(-1,2,7);ed=ed.reshape(-1,2,39,7,7)
  u=torch.rand((len(rr),1,40),device=d,generator=torch.Generator(device=d).manual_seed(2026126801+start))
  bias=loading_bias(w,[r['category'] for r in rr],39)
  plans={k:sample_paths(ini,ed,v,u)[:,0] for k,v in [('native',torch.zeros_like(bias)),('tilted',bias)]}
  arms={}
  for name,st in plans.items():
   vals,mov=observations(x.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu(),sc)
   extra=metrics(x.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu())
   items=[]
   for i,(v,e) in enumerate(zip(mov,extra)):
    vv=vals[vals[:,0]==i]
    nll={}
    for codes,label in [([0],'air_height'),([1],'contact_height'),([2,3],'pitch'),([4,5],'stick_velocity'),
                        ([6,7],'slide_velocity'),([8,9],'free_velocity')]:
     z=vv[np.isin(vv[:,1],codes)]
     nll[label]=float((.5*((z[:,3]-z[:,4])/z[:,5])**2+np.log(z[:,5]*np.sqrt(2*np.pi))).mean()) if len(z) else None
    items.append(dict(**v,**e,virtual_nll=nll))
   arms[name]=items
  for i,r in enumerate(rr):out.append(dict(id=r['source_id'],category=r['category'],native=arms['native'][i],tilted=arms['tilted'][i]))
 keys=('stick_cm_s','contact_height','air_clearance','event_error_s','event_f1_100ms','penetration_max_m')
 paired={k:ci([r['tilted'][k]-r['native'][k] for r in out if r['tilted'].get(k) is not None and r['native'].get(k) is not None]) for k in keys}
 nll={k:ci([r['tilted']['virtual_nll'][k]-r['native']['virtual_nll'][k] for r in out
  if r['tilted']['virtual_nll'][k] is not None and r['native']['virtual_nll'][k] is not None])
  for k in ('air_height','contact_height','pitch','stick_velocity','slide_velocity','free_velocity')}
 result=dict(n_sources=len(out),paired=paired,virtual_nll=nll,records=out,
  scope='Same recorded motions and geometry, sampled plans vary. Scores are virtual physical factors, not normalized motion likelihoods. Different state occupancy can change denominators.')
 dump(HERE/'results/contact_loading_prior_feasibility.json',result);print(json.dumps(dict(paired=paired,virtual_nll=nll)),flush=True)
if __name__=='__main__':main()
