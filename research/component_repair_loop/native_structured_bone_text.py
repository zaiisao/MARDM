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

@torch.inference_mode()
def main():
 torch.set_num_threads(2);d,model,post,ae=setup()
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 dw=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 fw=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 head=torch.load(STORE/'native_structured_expanded_fit.pt',map_location=d,weights_only=True)
 clip=MotionCLIP(67)
 clip.load_state_dict(torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar',
  map_location='cpu',weights_only=False)['contrast_model'])
 clip.to(d).eval().requires_grad_(False)
 bp=ROOT/'research/component_validation_pipeline/manifests'
 em=torch.tensor(read(bp/'eval_mean.json'),device=d).float();es=torch.tensor(read(bp/'eval_std.json'),device=d).float()
 rows=read(HERE/'manifests/physical_confirmation_R.json')['rows'];sc=read(baseline.STORE/'scales_64.json')
 folder=STORE/'native_structured_bone_text_R';folder.mkdir(exist_ok=True);records=[]
 for start in range(0,len(rows),4):
  path=folder/f'{start:04d}.json'
  if path.exists():records.extend(read(path));continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  txt=model.encode_text(caps).repeat_interleave(2,0)
  side=torch.arange(2,device=d).repeat(len(rr));fl=l.repeat_interleave(2)
  rng=torch.Generator(device=d).manual_seed(2026124300+start)
  mu,ch=post.geometry_population(txt,side)
  g=mu+torch.einsum('bij,bj->bi',ch,torch.randn(mu.shape,device=d,generator=rng))
  gc=g.reshape(-1,2,6)
  ini,edge=post.contact_prior(txt,g,side,196)
  st=sample_chain(ini.cpu(),torch.zeros(len(txt),196,7),edge.cpu(),fl.cpu(),1,
   torch.Generator().manual_seed(2026124300+start))[0].reshape(len(rr),2,196).to(d)
  results={};ys={}
  for label in ('P0','baseline','structured'):
   torch.manual_seed(2026124301+start)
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
     full=full+predict(torch.cat((hf,ep,full),-1),head)*(torch.arange(49,device=d)[None]<l[:,None]//4)[...,None]
    lat=full
   yy=ae.decode_for_valid_lengths(lat.transpose(1,2),l//4)
   if label=='structured':yy=project(root_contract(yy,baseline_y),baseline_y,m,sd)
   yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]));ys[label]=yy
   sim=torch.nn.functional.cosine_similarity(clip.encode_motion((yy*sd+m-em)/es,l),clip.encode_text(caps))
   _,mv=observations(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu(),sc)
   ex=metrics(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu())
   bones=bone_error(yy,ys['baseline'],l,m,sd) if label=='structured' else [0.]*len(rr)
   results[label]=[dict(**v,penetration_max_m=e['penetration_max_m'],event_error_s=e['event_error_s'],
    text_cosine=float(c),bone_rms_m=b) for v,e,c,b in zip(mv,ex,sim,bones)]
  batch=[dict(id=r['source_id'],**{k:v[i] for k,v in results.items()}) for i,r in enumerate(rr)]
  dump(path,batch);records.extend(batch);print(start+len(rr),'/',len(rows),flush=True)
 paired={base:{k:ci([r['structured'][k]-r[base][k] for r in records if r['structured'].get(k) is not None and
  r[base].get(k) is not None]) for k in records[0]['structured']} for base in ('baseline','P0')}
 margins={base:{k:ci([r['structured'][k]-.9*r[base][k] for r in records if r['structured'].get(k) is not None and
  r[base].get(k) is not None]) for k in ('root_travel_m','swing_speed')} for base in ('baseline','P0')}
 speed=ci([r['structured']['stick_cm_s']/r['baseline']['stick_cm_s'] for r in records
  if r['baseline'].get('stick_cm_s') and r['structured'].get('stick_cm_s') is not None])
 bone=ci([r['structured']['bone_rms_m'] for r in records])
 ok=bool(speed['ci95'][1]<=1.05 and bone['ci95'][1]<=.005 and
  paired['baseline']['penetration_max_m']['ci95'][1]<=.01 and
  all(paired[b]['text_cosine']['ci95'][0]>=-.02 for b in paired) and
  all(v['mean']>=0 for m in margins.values() for v in m.values()) and
  paired['baseline']['event_error_s']['ci95'][1]<0)
 out=dict(n=len(records),paired=paired,movement_margins=margins,speed_ratio=speed,bone=bone,gate_pass=ok,
  scope='Fresh R, text-sampled geometry and internal contact-prior paths. Structured decoded contract versus frozen combined baseline and P0. Paths are not independent truth.')
 dump(HERE/'results/native_structured_bone_text_R.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
