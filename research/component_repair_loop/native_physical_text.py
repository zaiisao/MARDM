"""Fresh caption-conditioned regression check for the native event/physical readouts."""
from common import *
from generator import setup
from event_plan import install as event_install, features as event_features
from temporal_plan import ordered
from native_event_physical_features import features as physical_features
from cv_stats import sample_chain
from physical import observations, NAMES
from physical_native import bone_error
from diagnostics.motion_metrics import metrics
from utils.evaluators import MotionCLIP
from contextlib import nullcontext

@torch.inference_mode()
def main():
 torch.set_num_threads(2);d,model,post,ae=setup()
 ew=torch.load(STORE/'event_plan.pt',map_location=d,weights_only=True)
 pw=torch.load(STORE/'decoded_event_fit.pt',map_location=d,weights_only=True)['w']
 nw=torch.load(STORE/'native_event_calibrated.pt',map_location=d,weights_only=True)['w']
 fw=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 clip=MotionCLIP(67)
 clip.load_state_dict(torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar',
  map_location='cpu',weights_only=False)['contrast_model'])
 clip.to(d).eval().requires_grad_(False)
 bp=ROOT/'research/component_validation_pipeline/manifests'
 em=torch.tensor(read(bp/'eval_mean.json'),device=d).float();es=torch.tensor(read(bp/'eval_std.json'),device=d).float()
 rows=read(HERE/'manifests/physical_confirmation_M.json')['rows']
 sc=read(baseline.STORE/'scales_64.json')
 folder=STORE/'native_physical_text_M';folder.mkdir(exist_ok=True)
 records=[]
 for start in range(0,len(rows),4):
  path=folder/f'{start:04d}.json'
  if path.exists():records.extend(read(path));continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  g,_=post.geometry_encoder(a,t,fl,side)
  frame,edge_ll=post.compatibility(a,t,g,fl)
  txt=model.encode_text(caps).repeat_interleave(2,0)
  ini,edge=post.contact_prior(txt,g,side,196)
  st=sample_chain(ini.cpu(),frame.cpu(),(edge+edge_ll).cpu(),fl.cpu(),1,
   torch.Generator().manual_seed(2026122901+start))[0].reshape(len(rr),2,196).to(d)
  results={};ys={}
  for label in ('P0','event','combined'):
   if label=='combined':
    lat=event_lat.clone()
    nt=lat.shape[-1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
    full=torch.nn.functional.pad(lat.transpose(1,2),(0,0,0,49-nt))
    pf=physical_features(ae,full,l,st,g.reshape(-1,2,6),m,sd)
    lat=lat+(pf[:,:nt]@fw*valid[...,None]).transpose(1,2)
   else:
    torch.manual_seed(2026122902+start)
    with (event_install(model,st,ew) if label=='event' else nullcontext()):
     lat=model.generate(caps,l//4,18,1,geometry=g.reshape(-1,12),
      contact_states=st[:,:,:4*int((l//4).max())])
    if label=='event':
     nt=lat.shape[-1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
     f=event_features(ordered(st[:,:,:4*nt],nt))
     lat=lat+((f@(pw+nw))*valid[...,None]).transpose(1,2)
     event_lat=lat.clone()
   yy=ae.decode_for_valid_lengths(lat,l//4)
   yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]));ys[label]=yy
   sim=torch.nn.functional.cosine_similarity(clip.encode_motion((yy*sd+m-em)/es,l),clip.encode_text(caps))
   gc=g.reshape(-1,2,6).cpu()
   _,mv=observations(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc,st.cpu(),sc)
   ex=metrics(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc,st.cpu())
   bones=bone_error(yy,ys['event'],l,m,sd) if label=='combined' else [0.]*len(rr)
   results[label]=[dict(**v,penetration_max_m=e['penetration_max_m'],event_error_s=e['event_error_s'],
    text_cosine=float(c),bone_rms_m=b) for v,e,c,b in zip(mv,ex,sim,bones)]
  batch=[dict(id=r['source_id'],**{k:v[i] for k,v in results.items()}) for i,r in enumerate(rr)]
  dump(path,batch);records.extend(batch);print(start+len(rr),'/',len(rows),flush=True)
 paired={};margins={}
 for base in ('event','P0'):
  paired[base]={k:ci([r['combined'][k]-r[base][k] for r in records
   if r['combined'].get(k) is not None and r[base].get(k) is not None]) for k in records[0]['combined']}
  margins[base]={k:ci([r['combined'][k]-.9*r[base][k] for r in records
   if r['combined'].get(k) is not None and r[base].get(k) is not None])
   for k in ('root_travel_m','swing_speed')}
 red=ci([1-r['combined']['stick_cm_s']/r['event']['stick_cm_s'] for r in records
  if r['event'].get('stick_cm_s') and r['combined'].get('stick_cm_s') is not None])
 q=paired['event'];bone=ci([r['combined']['bone_rms_m'] for r in records])
 ok=bool(red['mean']>=.1 and red['ci95'][0]>0 and q['episode_cm']['ci95'][1]<=0 and
  q['penetration_max_m']['ci95'][1]<=.01 and bone['ci95'][1]<=.005 and
  all(paired[b]['text_cosine']['ci95'][0]>=-.02 for b in paired) and
  all(v['mean']>=0 for vv in margins.values() for v in vv.values()))
 out=dict(n=len(records),paired=paired,movement_margins=margins,stick_reduction=red,bone_rms_m=bone,
  gate_pass=ok,scope='Native CFG1, recorded posterior paths and geometry; source-level paired bootstrap.')
 dump(HERE/'results/native_physical_text_M.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
