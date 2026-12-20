"""Native generation regression with recorded captions and frozen posterior plans."""
from common import *
from generator import setup
from cv_stats import sample_chain
from physical import observations
from diagnostics.motion_metrics import metrics
from utils.evaluators import MotionCLIP
import argparse
@torch.inference_mode()
def main(split):
 marker=HERE/f'results/generator_regression_{split}.json'
 if marker.exists():return
 d,model,post,ae=setup()
 candidate=torch.load(STORE/'generator_contact_delta.pt',map_location=d,weights_only=True)
 params=dict(model.named_parameters());original={k:params[k].detach().clone() for k in candidate}
 clip=MotionCLIP(67)
 clip.load_state_dict(torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar',map_location='cpu',weights_only=False)['contrast_model'])
 clip.to(d).eval().requires_grad_(False)
 bp=ROOT/'research/component_validation_pipeline/manifests'
 em=torch.tensor(read(bp/'eval_mean.json'),device=d).float();es=torch.tensor(read(bp/'eval_std.json'),device=d).float()
 sc=read(baseline.STORE/'scales_64.json')
 rows=baseline.panel(24) if split=='historical' else read(HERE/'manifests/splits.json')['splits'][split]
 if split=='development':rows=rows[:24]
 records=[]
 cache=STORE/('generator_regression_batches_'+split+'_'+sha(STORE/'generator_contact_delta.pt')[:12]);cache.mkdir(exist_ok=True)
 for start in range(0,len(rows),4):
  f=cache/f'{start:04d}.json'
  if f.exists():records.extend(read(f));continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  txt=model.encode_text(caps).repeat_interleave(2,0);g,_=post.geometry_encoder(a,t,fl,side)
  frame,vel=post.compatibility(a,t,g,fl);ini,edge=post.contact_prior(txt,g,side,a.shape[1])
  rng=torch.Generator().manual_seed(2026122060+start)
  st=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,rng)[0].reshape(len(rr),2,196).to(d)
  out={}
  for label,w in [('baseline',original),('repair',candidate)]:
   for k,v in w.items():params[k].copy_(v)
   torch.manual_seed(2026122061+start)
   lat=model.generate(caps,l//4,18,1,geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())])
   yy=ae.decode_for_valid_lengths(lat,l//4);yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
   sim=torch.nn.functional.cosine_similarity(clip.encode_motion((yy*sd+m-em)/es,l),clip.encode_text(caps))
   lc,mc,sdc,gc,stc=l.cpu(),m.cpu(),sd.cpu(),g.reshape(-1,2,6).cpu(),st.cpu()
   _,mov=observations(yy.cpu(),lc,mc,sdc,gc,stc,sc);extra=metrics(yy.cpu(),lc,mc,sdc,gc,stc)
   out[label]=[dict(**a,penetration_max_m=b['penetration_max_m'],event_error_s=b['event_error_s'],text_cosine=float(c)) for a,b,c in zip(mov,extra,sim.cpu())]
  batch=[dict(id=r['source_id'],**{k:v[i] for k,v in out.items()}) for i,r in enumerate(rr)]
  dump(f,batch);records.extend(batch);print(split,start+len(rr),'/',len(rows),flush=True)
 keys=('stick_cm_s','episode_cm','root_travel_m','swing_speed','penetration_max_m','event_error_s','text_cosine')
 out=dict(split=split,n=len(records),metrics={k:{m:ci([r[k][m] for r in records if r[k].get(m) is not None]) for m in keys} for k in ('baseline','repair')},
  paired={m:ci([r['repair'][m]-r['baseline'][m] for r in records if r['repair'].get(m) is not None and r['baseline'].get(m) is not None]) for m in keys},
  movement_margin={m:ci([r['repair'][m]-.9*r['baseline'][m] for r in records if r['repair'].get(m) is not None and r['baseline'].get(m) is not None]) for m in ('root_travel_m','swing_speed')},
  scope='Matched recorded captions, P3 posterior plans, native CFG1; historical panel is reused for regression only.')
 dump(STORE/f'generator_regression_{split}_cases.json',records);dump(marker,out);print(json.dumps(out['paired']),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['historical','development','confirmation_C']);main(p.parse_args().split)
