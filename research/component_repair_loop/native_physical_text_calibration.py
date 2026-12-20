"""Select a conservative output scale on matched native training-source captions."""
from common import *
from generator import setup
from event_plan import install as event_install, features as event_features
from temporal_plan import ordered
from native_event_physical_features import features as physical_features
from cv_stats import sample_chain
from physical import observations
from physical_native import bone_error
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
  map_location='cpu',weights_only=False)['contrast_model']);clip.to(d).eval().requires_grad_(False)
 bp=ROOT/'research/component_validation_pipeline/manifests'
 em=torch.tensor(read(bp/'eval_mean.json'),device=d).float();es=torch.tensor(read(bp/'eval_std.json'),device=d).float()
 rows=read(HERE/'manifests/splits.json')['splits']['train'][:32]
 sc=read(baseline.STORE/'scales_64.json')
 folder=STORE/'native_physical_text_calibration';folder.mkdir(exist_ok=True)
 scales=(0.,.5,.75,1.);records=[]
 for start in range(0,len(rows),4):
  path=folder/f'{start:04d}.json'
  if path.exists():records.extend(read(path));continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  g,_=post.geometry_encoder(a,t,fl,side);frame,ell=post.compatibility(a,t,g,fl)
  txt=model.encode_text(caps).repeat_interleave(2,0);ini,edge=post.contact_prior(txt,g,side,196)
  st=sample_chain(ini.cpu(),frame.cpu(),(edge+ell).cpu(),fl.cpu(),1,
   torch.Generator().manual_seed(2026123101+start))[0].reshape(len(rr),2,196).to(d)
  def decode(lat):
   y=ae.decode_for_valid_lengths(lat,l//4)
   return torch.nn.functional.pad(y,(0,0,0,196-y.shape[1]))
  def text(y):return torch.nn.functional.cosine_similarity(clip.encode_motion((y*sd+m-em)/es,l),clip.encode_text(caps)).tolist()
  torch.manual_seed(2026123102+start)
  lat=model.generate(caps,l//4,18,1,geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())])
  pt=text(decode(lat))
  torch.manual_seed(2026123102+start)
  with event_install(model,st,ew):
   lat=model.generate(caps,l//4,18,1,geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())])
  nt=lat.shape[-1];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
  f=event_features(ordered(st[:,:,:4*nt],nt));lat=lat+((f@(pw+nw))*valid[...,None]).transpose(1,2)
  y0=decode(lat);et=text(y0)
  _,base=observations(y0.cpu(),l.cpu(),m.cpu(),sd.cpu(),g.reshape(-1,2,6).cpu(),st.cpu(),sc)
  pf=physical_features(ae,torch.nn.functional.pad(lat.transpose(1,2),(0,0,0,49-nt)),l,st,g.reshape(-1,2,6),m,sd)
  batch=[dict(id=r['source_id'],scales={}) for r in rr]
  for alpha in scales:
   yy=decode(lat+((pf[:,:nt]@fw*alpha)*valid[...,None]).transpose(1,2))
   tt=text(yy);bb=bone_error(yy,y0,l,m,sd)
   _,mv=observations(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),g.reshape(-1,2,6).cpu(),st.cpu(),sc)
   for i,v in enumerate(batch):
    s0=base[i]['stick_cm_s'];s1=mv[i]['stick_cm_s']
    v['scales'][str(alpha)]=dict(bone=bb[i],text_vs_P0=tt[i]-pt[i],text_vs_event=tt[i]-et[i],
     reduction=1-s1/s0 if s0 and s1 is not None else None)
  dump(path,batch);records.extend(batch);print(start+len(rr),'/',len(rows),flush=True)
 stats={}
 for a in scales:
  stats[str(a)]={k:ci([r['scales'][str(a)][k] for r in records if r['scales'][str(a)][k] is not None])
   for k in ('bone','text_vs_P0','text_vs_event','reduction')}
 def ok(a):
  q=stats[str(a)]
  return q['bone']['ci95'][1]<=.0045 and all(q[k]['ci95'][0]>=-.02 for k in ('text_vs_P0','text_vs_event')) and q['reduction']['mean']>=.1 and q['reduction']['ci95'][0]>0
 eligible=[a for a in scales if a>0 and ok(a)];alpha=max(eligible) if eligible else None
 out=dict(n=len(records),scales=stats,selected_scale=alpha,scope='Training sources only, matched native text and posterior paths.')
 if alpha is not None:
  dest=STORE/'native_event_physical_text_calibrated.pt';torch.save(dict(w=(fw*alpha).cpu()),dest);out['sha256']=sha(dest)
 dump(HERE/'results/native_physical_text_calibration.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
