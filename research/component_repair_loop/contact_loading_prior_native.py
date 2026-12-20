"""Check downstream effects of the scoped loading prior on 40-frame native generation."""
from common import *
from repairs.contact_loading_prior import load_weights,loading_bias,sample_paths
from cv_stats import sample_chain
from physical import observations
from diagnostics.motion_metrics import metrics
from utils.evaluators import MotionCLIP
import re

def category(caption):
 s=caption.lower()
 if re.search(r'\b(then|and|while|before|after)\b',s):return None
 hits=[c for c,p in [('stairs',r'\bstair'),('running',r'\b(run\w*|ran|jog\w*)\b'),
  ('hopping_jumping',r'\b(hop\w*|jump\w*)\b'),('walking',r'\b(walk\w*|stroll\w*)\b'),
  ('stationary_other',r'\b(stand\w*|stood|stationary)\b')] if re.search(p,s)]
 return hits[0] if len(hits)==1 else None

def planstat(st,n):
 g=st[:,:n]!=0
 return dict(left=float(g[0].float().mean()),right=float(g[1].float().mean()),
             alternation=float((g[0]!=g[1]).float().mean()),both=float((g[0]&g[1]).float().mean()))

@torch.inference_mode()
def main():
 d=device();model,post,ae=baseline.models(d,'P0')
 rows=read(HERE/'manifests/splits.json')['splits']['development']
 eligible=[dict(r,category=category(r['caption']),frames=40) for r in rows
           if r['frames']>=40 and category(r['caption']) is not None]
 rrall=eligible[:24];sc=read(baseline.STORE/'scales_64.json')
 clip=MotionCLIP(67);ck='/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar'
 clip.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['contrast_model'])
 clip.to(d).eval().requires_grad_(False)
 em=torch.tensor(read(ROOT/'research/component_validation_pipeline/manifests/eval_mean.json'),device=d).float()
 es=torch.tensor(read(ROOT/'research/component_validation_pipeline/manifests/eval_std.json'),device=d).float()
 w=load_weights(d);records=[]
 for start in range(0,len(rrall),4):
  rr=rrall[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  g,_=post.geometry_encoder(a,t,fl,side)
  txt=model.encode_text(caps).repeat_interleave(2,0)
  ini,ed=post.contact_prior(txt,g,side,40)
  frame,vel=post.compatibility(a,t,g,fl)
  reference=sample_chain(ini.cpu(),frame[:,:40].cpu(),(ed+vel[:,:39]).cpu(),fl.cpu(),1,
   torch.Generator().manual_seed(2026126800+start))[0].reshape(len(rr),2,40).to(d)
  ini=ini.reshape(len(rr),2,7);ed=ed.reshape(len(rr),2,39,7,7);gc=g.reshape(-1,2,6)
  u=torch.rand((len(rr),1,40),device=d,generator=torch.Generator(device=d).manual_seed(2026126801+start))
  bias=loading_bias(w,[r['category'] for r in rr],39)
  plans={'native':sample_paths(ini,ed,torch.zeros_like(bias),u)[:,0],
         'tilted':sample_paths(ini,ed,bias,u)[:,0]}
  batch=[dict(id=r['source_id'],category=r['category'],reference=planstat(reference[i],40),arms={}) for i,r in enumerate(rr)]
  for arm,st in plans.items():
   full=torch.zeros(len(rr),2,196,dtype=torch.long,device=d);full[:,:,:40]=st
   torch.manual_seed(2026126802+start)
   z=model.generate(caps,l//4,18,1,geometry=gc.reshape(-1,12),contact_states=st)
   yy=ae.decode_for_valid_lengths(z,l//4)
   yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
   sim=torch.nn.functional.cosine_similarity(clip.encode_motion((yy*sd+m-em)/es,l),clip.encode_text(caps))
   levels={}
   for lab,s in [('fixed',reference),('supplied',st)]:
    vals,mov=observations(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),s.cpu(),sc)
    ext=metrics(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),s.cpu())
    levels[lab]=[dict(**v,**e,text_cosine=float(sim[i])) for i,(v,e) in enumerate(zip(mov,ext))]
   for i in range(len(rr)):
    batch[i]['arms'][arm]=dict(plan=planstat(st[i],40),**{k:v[i] for k,v in levels.items()})
  records.extend(batch);print('processed',len(records),'/',len(rrall),flush=True)
 keys=('stick_cm_s','episode_cm','contact_height','penetration_max_m','event_error_s',
       'event_f1_100ms','root_travel_m','swing_speed','body_speed','text_cosine','cancellation')
 paired={}
 for level in ('fixed','supplied'):
  paired[level]={k:ci([r['arms']['tilted'][level][k]-r['arms']['native'][level][k] for r in records
   if r['arms']['tilted'][level].get(k) is not None and r['arms']['native'][level].get(k) is not None]) for k in keys}
 plans={k:{a:ci([abs(r['arms'][a]['plan'][k]-r['reference'][k]) for r in records])
           for a in plans} for k in ('left','right','alternation','both')}
 out=dict(n_sources=len(records),n_eligible=len(eligible),paired=paired,plan_discrepancy=plans,
  records=records,scope='First 24 eligible development sources, 40-frame crops, CFG1 MAR18, one matched seed. '
  'Geometry and reference plans inferred from motion. Categories are explicit caption keyword matches. '
  'Fixed scoring uses common reference paths; supplied scoring changes the target. No independent seven-state truth.')
 dump(HERE/'results/contact_loading_prior_native.json',out)
 print(json.dumps(paired),flush=True)
if __name__=='__main__':main()
