"""Paired native generation check for the accepted geometry mean adapter."""
from common import *
from repairs.geometry_mean import corrected_mean
from cv_stats import sample_chain
from physical import observations
from diagnostics.motion_metrics import metrics
from utils.evaluators import MotionCLIP
import argparse
@torch.inference_mode()
def main(split):
 marker=HERE/f'results/geometry_downstream_{split}.json'
 if marker.exists():return
 d=device();model,post,ae=baseline.models(d,'P0')
 w=torch.load(STORE/'geometry_mean_adapter.pt',map_location=d,weights_only=True)
 clip=MotionCLIP(67)
 ck='/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar'
 clip.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['contrast_model'])
 clip.to(d).eval().requires_grad_(False)
 basepath=ROOT/'research/component_validation_pipeline/manifests'
 em=torch.tensor(read(basepath/'eval_mean.json'),device=d).float()
 es=torch.tensor(read(basepath/'eval_std.json'),device=d).float()
 sc=read(baseline.STORE/'scales_64.json')
 rows=read(HERE/'manifests/splits.json')['splits'][split]
 if split=='development':rows=rows[:32]
 records=[]
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  txt=model.encode_text(caps);side=torch.arange(2,device=d).repeat(len(rr));te=txt.repeat_interleave(2,0)
  mu,ch=post.geometry_population(te,side)
  gen=torch.Generator(device=d).manual_seed(2026122050+start)
  eps=torch.randn(mu.shape,device=d,generator=gen);new=corrected_mean(te,side,mu,w)
  out={}
  for label,mean in [('baseline',mu),('repair',new)]:
   g=mean+torch.einsum('bij,bj->bi',ch,eps)
   ini,edge=post.contact_prior(te,g,side,196)
   rng=torch.Generator().manual_seed(2026122051+start)
   st=sample_chain(ini.cpu(),torch.zeros(len(side),196,7),(edge).cpu(),
    l.repeat_interleave(2).cpu(),1,rng)[0].reshape(len(rr),2,196).to(d)
   torch.manual_seed(2026122052+start)
   lat=model.generate(caps,l//4,18,1,geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())])
   yy=ae.decode_for_valid_lengths(lat,l//4)
   yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
   sim=torch.nn.functional.cosine_similarity(clip.encode_motion((yy*sd+m-em)/es,l),clip.encode_text(caps))
   lc,mc,sdc,gc,stc=l.cpu(),m.cpu(),sd.cpu(),g.reshape(-1,2,6).cpu(),st.cpu()
   _,mov=observations(yy.cpu(),lc,mc,sdc,gc,stc,sc)
   extra=metrics(yy.cpu(),lc,mc,sdc,gc,stc)
   out[label]=[dict(**a,**b,text_cosine=float(c)) for a,b,c in zip(mov,extra,sim.cpu())]
  for i,r in enumerate(rr):records.append(dict(id=r['source_id'],**{k:v[i] for k,v in out.items()}))
 keys=('stick_cm_s','root_travel_m','swing_speed','penetration_max_m','text_cosine','contact_proxy_f1')
 result=dict(split=split,n=len(records),metrics={k:{m:ci([r[k].get(m) for r in records if r[k].get(m) is not None])
  for m in keys} for k in ('baseline','repair')},
  paired={m:ci([r['repair'][m]-r['baseline'][m] for r in records if r['repair'].get(m) is not None and r['baseline'].get(m) is not None]) for m in keys},
  movement_margin={m:ci([r['repair'][m]-.9*r['baseline'][m] for r in records if r['repair'].get(m) is not None and r['baseline'].get(m) is not None]) for m in ('root_travel_m','swing_speed')},
  scope='Text-conditioned prior geometry and contact paths; fixed paired noise, CFG1. Plans differ and fixed-plan denominators can differ.')
 dump(STORE/f'geometry_downstream_{split}_cases.json',records);dump(marker,result);print(json.dumps(result['paired']),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','confirmation_B']);main(p.parse_args().split)
