"""Fresh caption-conditioned regression for the native head candidate."""
from common import *
from generator import setup
from event_plan import install as event_install,features as event_features
from temporal_plan import ordered
from native_event_physical_features import features as physical_features
from native_absolute_event_fit import height_features
from native_oracle_distill_expanded import predict
from native_joint_event_ladder import observe
from native_oracle_horizontal_contract import root_contract
from bone_contract import project
from cv_stats import sample_chain
from physical import observations
from physical_native import bone_error
from diagnostics.motion_metrics import metrics
from utils.evaluators import MotionCLIP
from contextlib import nullcontext
from structured_nonlinear_features import expand

@torch.inference_mode()
def main(split,shard=None):
 torch.set_num_threads(2);d,model,post,ae=setup()
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 dw=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 fw=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 head=torch.load(STORE/'structured_nonlinear_fit.pt',map_location=d,weights_only=True)
 clip=MotionCLIP(67)
 clip.load_state_dict(torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar',
  map_location='cpu',weights_only=False)['contrast_model'])
 clip.to(d).eval().requires_grad_(False)
 bp=ROOT/'research/component_validation_pipeline/manifests'
 em=torch.tensor(read(bp/'eval_mean.json'),device=d).float();es=torch.tensor(read(bp/'eval_std.json'),device=d).float()
 rows=(read(HERE/f'manifests/physical_confirmation_{split[-1]}.json')['rows'] if split in ('confirmation_S','prior_R') else read(HERE/'manifests/splits.json')['splits']['development'][:24]);sc=read(baseline.STORE/'scales_64.json')
 folder=STORE/f'structured_nonlinear_native_{split}';folder.mkdir(exist_ok=True);records=[]
 for start in (range(0,len(rows),4) if shard is None else range(shard*4,len(rows),8)):
  path=folder/f'{start:04d}.json'
  if path.exists():records.extend(read(path));continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  if split=='prior_R':
   txt=model.encode_text(caps).repeat_interleave(2,0)
   side=torch.arange(2,device=d).repeat(len(rr));fl=l.repeat_interleave(2)
   mu,ch=post.geometry_population(txt,side)
   rng=torch.Generator(device=d).manual_seed(2026124600+start)
   g=mu+torch.einsum('bij,bj->bi',ch,torch.randn(mu.shape,device=d,generator=rng))
   gc=g.reshape(-1,2,6);ini,edge=post.contact_prior(txt,g,side,196)
   frame=torch.zeros(len(txt),196,7)
   st=sample_chain(ini.cpu(),frame,edge.cpu(),fl.cpu(),1,
    torch.Generator().manual_seed(2026124600+start))[0].reshape(len(rr),2,196).to(d)
  else:
   _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
   g,_=post.geometry_encoder(a,t,fl,side);gc=g.reshape(-1,2,6)
   frame,vel=post.compatibility(a,t,g,fl);txt=model.encode_text(caps).repeat_interleave(2,0)
   ini,edge=post.contact_prior(txt,g,side,196)
   st=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,
    torch.Generator().manual_seed(2026124600+start))[0].reshape(len(rr),2,196).to(d)
  results={};ys={}
  for label in ('P0','baseline','structured'):
   torch.manual_seed(2026124601+start)
   with (event_install(model,st,ew) if label!='P0' else nullcontext()):
    lat=model.generate(caps,l//4,18,1,geometry=gc.reshape(-1,12),
      contact_states=st[:,:,:4*int((l//4).max())]).transpose(1,2)
   if label!='P0':
    nt=lat.shape[1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
    ef=event_features(ordered(st[:,:,:4*nt],nt))
    lat=lat+((ef@(dw+nw))*valid[...,None])
    full=torch.nn.functional.pad(lat,(0,0,0,49-nt))
    pf=physical_features(ae,full,l,st,gc,m,sd)
    full=full+((pf@fw)*(torch.arange(49,device=d)[None]<l[:,None]//4)[...,None])
    if label=='structured':
     baseline_y=ae.decode_for_valid_lengths(full.transpose(1,2),l//4)
     low,*_=observe(ae,full,l,st,gc,m,sd)
     hf=height_features(low[:,None],st[:,None],l)[:,0]
     ep=torch.nn.functional.pad(ef,(0,0,0,49-nt))
     full=full+predict(expand(torch.cat((hf,ep,full),-1),head),head)*(torch.arange(49,device=d)[None]<l[:,None]//4)[...,None]
    lat=full
   yy=ae.decode_for_valid_lengths(lat.transpose(1,2),l//4)
   if label=='structured':yy=project(root_contract(yy,baseline_y),baseline_y,m,sd)
   yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]));ys[label]=yy
   sim=torch.nn.functional.cosine_similarity(clip.encode_motion((yy*sd+m-em)/es,l),clip.encode_text(caps))
   _,mv=observations(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu(),sc)
   ex=metrics(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu())
   bones=bone_error(yy,ys['baseline'],l,m,sd) if label in ('baseline','structured') else [0.]*len(rr)
   results[label]=[dict(**v,penetration_max_m=e['penetration_max_m'],event_error_s=e['event_error_s'],event_f1_100ms=e['event_f1_100ms'],
    text_cosine=float(c),bone_rms_m=b) for v,e,c,b in zip(mv,ex,sim,bones)]
  batch=[dict(id=r['source_id'],**{k:v[i] for k,v in results.items()}) for i,r in enumerate(rr)]
  dump(path,batch);records.extend(batch);print(start+len(rr),'/',len(rows),flush=True)
 if shard is not None:return
 paired={base:{k:ci([r['structured'][k]-r[base][k] for r in records if r['structured'].get(k) is not None and
  r[base].get(k) is not None]) for k in records[0]['structured']} for base in ('baseline','P0')}
 margins={base:{k:ci([r['structured'][k]-.9*r[base][k] for r in records if r['structured'].get(k) is not None and
  r[base].get(k) is not None]) for k in ('root_travel_m','swing_speed')} for base in ('baseline','P0')}
 speed=ci([r['structured']['stick_cm_s']/r['baseline']['stick_cm_s'] for r in records
  if r['baseline'].get('stick_cm_s') and r['structured'].get('stick_cm_s') is not None])
 bone=paired['baseline']['bone_rms_m']
 levels={label:{k:ci([r[label][k] for r in records]) for k in records[0][label]} for label in ('baseline','structured')}
 ok=bool(levels['structured']['event_f1_100ms']['mean']>=.5 and levels['structured']['event_error_s']['mean']<=.1 and
  speed['ci95'][1]<=1.05 and bone['ci95'][1]<=.0005 and
  paired['baseline']['penetration_max_m']['ci95'][1]<=.01 and
  paired['baseline']['event_error_s']['ci95'][1]<0 and
  all(paired[b]['text_cosine']['ci95'][0]>=-.02 for b in paired) and
  all(v['mean']>=0 for m in margins.values() for v in m.values()))
 out=dict(n=len(records),levels=levels,paired=paired,movement_margins=margins,speed_ratio=speed,bone=bone,gate_pass=ok,
  scope='Native actual captions and recorded posterior plans. Bone gate uses change in baseline-median RMS, with 0.5 mm upper margin. Structured versus combined baseline and P0.')
 dump(HERE/f'results/structured_nonlinear_native_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','confirmation_S','prior_R']);p.add_argument('--shard',type=int,choices=[0,1]);a=p.parse_args();main(a.split,a.shard)
