"""Evaluate paired-local repair on matched native generations and local plans."""
from common import *
from paired_local import CFG,local_indices
from generator import setup
from cv_stats import sample_chain
from physical import observations
from diagnostics.motion_metrics import metrics
from models.foot_contact.inference import recover_world_joints
from models.foot_contact.geometry import support_point_positions
from utils.evaluators import MotionCLIP
import argparse
@torch.inference_mode()
def main(split):
 suffix='_128' if split=='development' else ''
 marker=HERE/f'results/shared_head_{split}{suffix}.json'
 if marker.exists():return
 d,model,post,ae=setup()
 candidate=torch.load(STORE/'shared_head_delta.pt',map_location=d,weights_only=True)
 params=dict(model.named_parameters());original={k:params[k].detach().clone() for k in candidate}
 clip=MotionCLIP(67)
 clip.load_state_dict(torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar',map_location='cpu',weights_only=False)['contrast_model'])
 clip.to(d).eval().requires_grad_(False)
 bp=ROOT/'research/component_validation_pipeline/manifests'
 em=torch.tensor(read(bp/'eval_mean.json'),device=d).float();es=torch.tensor(read(bp/'eval_std.json'),device=d).float()
 sc=read(baseline.STORE/'scales_64.json')
 rows=baseline.panel(24) if split=='historical' else read(HERE/'manifests/splits.json')['splits'][split]
 if split=='development':rows=rows[:128]
 cache=STORE/('shared_head_eval_batches_'+split+'_'+sha(STORE/'shared_head_delta.pt')[:12]);cache.mkdir(exist_ok=True)
 records=[]
 for start in range(0,len(rows),4):
  f=cache/f'{start:04d}.json'
  if f.exists():records.extend(read(f));continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  txt=model.encode_text(caps).repeat_interleave(2,0);g,_=post.geometry_encoder(a,t,fl,side)
  frame,vel=post.compatibility(a,t,g,fl);ini,edge=post.contact_prior(txt,g,side,a.shape[1])
  rng=torch.Generator().manual_seed(CFG['seed']+start)
  st=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,rng)[0].reshape(len(rr),2,196).to(d)
  plans={}
  for sign in (-1,1):
   ss=torch.zeros_like(st)
   for i,n in enumerate(l.tolist()):
    ix,_,_=local_indices(n,d,sign);ss[i,:,:n]=st[i,:,ix.round().long().clamp(0,n-1)]
   plans[sign]=ss
  results={}
  for name,w in [('baseline',original),('repair',candidate)]:
   for k,v in w.items():params[k].copy_(v)
   preds={};ms={}
   for sign,ss in plans.items():
    torch.manual_seed(2026122080+start)
    lat=model.generate(caps,l//4,18,1,geometry=g.reshape(-1,12),contact_states=ss[:,:,:4*int((l//4).max())])
    yy=ae.decode_for_valid_lengths(lat,l//4);yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
    sim=torch.nn.functional.cosine_similarity(clip.encode_motion((yy*sd+m-em)/es,l),clip.encode_text(caps))
    lc,mc,sdc,gc,stc=l.cpu(),m.cpu(),sd.cpu(),g.reshape(-1,2,6).cpu(),ss.cpu()
    _,mov=observations(yy.cpu(),lc,mc,sdc,gc,stc,sc);extra=metrics(yy.cpu(),lc,mc,sdc,gc,stc)
    j=recover_world_joints(yy.cpu(),lc,mc,sdc)
    aa=j[:,:,[7,8]].permute(0,2,1,3);tt=j[:,:,[10,11]].permute(0,2,1,3)
    pts=support_point_positions(aa.reshape(-1,196,3),tt.reshape(-1,196,3),gc.reshape(-1,6)).reshape(-1,2,196,3,3)
    low=pts[...,1].min(-1).values
    preds[sign]=torch.sigmoid((.04-low)/.01)
    ms[sign]=[dict(**m0,penetration_max_m=e['penetration_max_m'],event_error_s=e['event_error_s'],text_cosine=float(c)) for m0,e,c in zip(mov,extra,sim.cpu())]
   arr=[]
   for i,n in enumerate(l.tolist()):
    delta=((plans[1][i,:,:n]!=0).float()-(plans[-1][i,:,:n]!=0).float()).cpu()
    response=preds[1][i,:,:n]-preds[-1][i,:,:n];den=float(delta.square().sum())
    v={'timing_response':float((response*delta).sum()/den) if den>=4 else None}
    for k in ('stick_cm_s','root_travel_m','swing_speed','penetration_max_m','event_error_s','text_cosine'):
     a,b=ms[-1][i][k],ms[1][i][k]
     v[k]=(a+b)/2 if a is not None and b is not None else None
    arr.append(v)
   results[name]=arr
  batch=[dict(id=r['source_id'],**{k:v[i] for k,v in results.items()}) for i,r in enumerate(rr)]
  dump(f,batch);records.extend(batch);print(split,start+len(rr),'/',len(rows),flush=True)
 keys=tuple(records[0]['baseline'])
 out=dict(split=split,n=len(records),metrics={k:{m:ci([r[k][m] for r in records if r[k][m] is not None]) for m in keys} for k in ('baseline','repair')},
  paired={m:ci([r['repair'][m]-r['baseline'][m] for r in records if r['repair'][m] is not None and r['baseline'][m] is not None]) for m in keys},
  movement_margin={m:ci([r['repair'][m]-.9*r['baseline'][m] for r in records if r['repair'][m] is not None and r['baseline'][m] is not None]) for m in ('root_travel_m','swing_speed')},
  scope='Native CFG1 with paired +/- retimed P3 paths, fixed captions, geometry and random draws. Timing response is signed projection of soft generated ground-contact difference onto supplied binary contact difference; sources with fewer than four changed foot-frames excluded for timing only.')
 dump(STORE/f'shared_head_{split}_cases.json',records);dump(marker,out);print(json.dumps(out['paired']),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','historical','confirmation_C']);main(p.parse_args().split)
