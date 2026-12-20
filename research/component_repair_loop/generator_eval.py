"""Native generation screen for the context-consistent adapter candidate."""
from common import *
from generator import setup,CONFIG
from physical import observations
from diagnostics.motion_metrics import metrics
from diagnostics.feasible_plan_execution import contract,CAPTION
from models.foot_contact.inference import recover_world_joints
from models.foot_contact.geometry import support_point_positions
from utils.evaluators import MotionCLIP
import argparse

def av(x):return float(x.mean()) if x.numel() else None
@torch.inference_mode()
def main(split):
 marker=HERE/f'results/generator_{split}.json'
 if marker.exists():return
 d,model,post,ae=setup()
 candidate=torch.load(STORE/'generator_contact_delta.pt',map_location=d,weights_only=True)
 params=dict(model.named_parameters())
 if not candidate or not set(candidate)<=set(params):raise ValueError('Invalid adapter checkpoint')
 original={k:params[k].detach().clone() for k in candidate}
 clip=MotionCLIP(67)
 clip.load_state_dict(torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar',map_location='cpu',weights_only=False)['contrast_model'])
 clip.to(d).eval().requires_grad_(False)
 bp=ROOT/'research/component_validation_pipeline/manifests'
 em=torch.tensor(read(bp/'eval_mean.json'),device=d).float();es=torch.tensor(read(bp/'eval_std.json'),device=d).float()
 sc=read(baseline.STORE/'scales_64.json')
 rows=read(HERE/'manifests/splits.json')['splits'][split]
 if split=='development':rows=rows[:24]
 records=[]
 cache=STORE/('generator_batches_'+split+'_'+sha(STORE/'generator_contact_delta.pt')[:12]);cache.mkdir(exist_ok=True)
 for start in range(0,len(rows),4):
  batchfile=cache/f'{start:04d}.json'
  if batchfile.exists():
   records.extend(read(batchfile));continue
  batch_records=[]
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d)
  _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  g,_=post.geometry_encoder(a,t,fl,side);g=g.reshape(-1,2,6)
  modes={mode:contract(l,g,mode) for mode in ('stick','hop_early','hop_late','left_hop')}
  results={}
  for label,weights in [('baseline',original),('repair',candidate)]:
   for k,v in weights.items():params[k].copy_(v)
   vals={}
   for mode,(st,h,early,late,_) in modes.items():
    torch.manual_seed(2026122040+start)
    pri=torch.rand(len(rr),int((l//4).max()),device=d)
    lat=model.generate([CAPTION]*len(rr),l//4,18,1,geometry=g.reshape(-1,12),
      contact_states=st[:,:,:4*int((l//4).max())],initial_priorities=pri)
    yy=ae.decode_for_valid_lengths(lat,l//4)
    yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
    sim=torch.nn.functional.cosine_similarity(clip.encode_motion((yy*sd+m-em)/es,l),clip.encode_text([CAPTION]*len(rr)))
    lc,mc,sdc,gc,stc=l.cpu(),m.cpu(),sd.cpu(),g.cpu(),st.cpu()
    _,mov=observations(yy.cpu(),lc,mc,sdc,gc,stc,sc)
    extra=metrics(yy.cpu(),lc,mc,sdc,gc,stc)
    jj=recover_world_joints(yy.cpu(),lc,mc,sdc)
    an=jj[:,:,[7,8]].permute(0,2,1,3);to=jj[:,:,[10,11]].permute(0,2,1,3)
    pts=support_point_positions(an.reshape(-1,196,3),to.reshape(-1,196,3),gc.reshape(-1,6)).reshape(-1,2,196,3,3)
    low=pts[...,1].min(-1).values
    out=[]
    for i,n in enumerate(lc.tolist()):
     el=early[i,:n].cpu();la=late[i,:n].cpu()
     out.append(dict(**mov[i],penetration_max_m=extra[i]['penetration_max_m'],text_cosine=float(sim[i]),
       early_left=av(low[i,0,:n][el]),early_right=av(low[i,1,:n][el]),
       late_left=av(low[i,0,:n][la]),late_right=av(low[i,1,:n][la])))
    vals[mode]=out
   results[label]=vals
  for i,r in enumerate(rr):
   obj={}
   for label,v in results.items():
    e=v['hop_early'][i];late=v['hop_late'][i];left=v['left_hop'][i];s=v['stick'][i]
    timing=((e['early_left']+e['early_right']-e['late_left']-e['late_right'])-
       (late['early_left']+late['early_right']-late['late_left']-late['late_right']))/2
    lateral=(left['early_left']-left['early_right'])-(e['early_left']-e['early_right'])
    obj[label]=dict(timing_m=timing,laterality_m=lateral,stick_cm_s=s['stick_cm_s'],
       root_travel_m=e['root_travel_m'],swing_speed=e['swing_speed'],
       penetration_max_m=max(v[m][i]['penetration_max_m'] for m in v),
       text_cosine=e['text_cosine'])
   batch_records.append(dict(id=r['source_id'],**obj))
  dump(batchfile,batch_records);records.extend(batch_records)
  print(split,start+len(rr),'/',len(rows),flush=True)
 keys=tuple(records[0]['baseline'])
 out=dict(split=split,n=len(records),metrics={k:{m:ci([r[k][m] for r in records if r[k][m] is not None]) for m in keys} for k in ('baseline','repair')},
   paired={m:ci([r['repair'][m]-r['baseline'][m] for r in records if r['repair'][m] is not None and r['baseline'][m] is not None]) for m in keys},
   movement_margin={m:ci([r['repair'][m]-.9*r['baseline'][m] for r in records if r['repair'][m] is not None and r['baseline'][m] is not None]) for m in ('root_travel_m','swing_speed')},
   scope='Constructive planar plans, neutral text, matched native CFG1 seeds and geometry; proxy contact timing, not independent full-body truth.')
 dump(STORE/f'generator_{split}_cases.json',records);dump(marker,out);print(json.dumps(out['paired']),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','confirmation_C']);main(p.parse_args().split)
