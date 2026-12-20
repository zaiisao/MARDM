"""Test transfer of paired-head adaptation to independently fitted loading plans."""
from common import *
from contact_loading_prior_native import category
from contact_loading_prior_response import low_height
from repairs.contact_loading_prior import load_weights,loading_bias,sample_paths
from cv_stats import sample_chain
from physical import observations
from diagnostics.motion_metrics import metrics
from utils.evaluators import MotionCLIP

@torch.inference_mode()
def main():
 d=device();model,post,ae=baseline.models(d,'P0')
 candidate=torch.load(STORE/'shared_head_delta.pt',map_location=d,weights_only=True)
 params=dict(model.named_parameters());original={k:params[k].detach().clone() for k in candidate}
 rows=read(HERE/'manifests/splits.json')['splits']['development']
 rrall=[dict(r,category=category(r['caption']),frames=40) for r in rows
        if r['frames']>=40 and category(r['caption']) is not None][:24]
 sc=read(baseline.STORE/'scales_64.json')
 clip=MotionCLIP(67)
 clip.load_state_dict(torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar',map_location='cpu',weights_only=False)['contrast_model'])
 clip.to(d).eval().requires_grad_(False)
 bp=ROOT/'research/component_validation_pipeline/manifests'
 em=torch.tensor(read(bp/'eval_mean.json'),device=d).float();es=torch.tensor(read(bp/'eval_std.json'),device=d).float()
 w=load_weights(d);records=[]
 for start in range(0,len(rrall),4):
  rr=rrall[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  g,_=post.geometry_encoder(a,t,fl,side);gc=g.reshape(-1,2,6)
  txt=model.encode_text(caps).repeat_interleave(2,0)
  ini,ed=post.contact_prior(txt,g,side,40)
  frame,vel=post.compatibility(a,t,g,fl)
  ref=sample_chain(ini.cpu(),frame[:,:40].cpu(),(ed+vel[:,:39]).cpu(),fl.cpu(),1,
   torch.Generator().manual_seed(2026126800+start))[0].reshape(len(rr),2,40).to(d)
  ini=ini.reshape(len(rr),2,7);ed=ed.reshape(len(rr),2,39,7,7)
  u=torch.rand((len(rr),1,40),device=d,generator=torch.Generator(device=d).manual_seed(2026126801+start))
  bias=loading_bias(w,[r['category'] for r in rr],39)
  plans={'native':sample_paths(ini,ed,torch.zeros_like(bias),u)[:,0],
         'tilted':sample_paths(ini,ed,bias,u)[:,0]}
  batch=[dict(id=r['source_id'],category=r['category']) for r in rr]
  for name,weights in [('baseline',original),('repair',candidate)]:
   for k,v in weights.items():params[k].copy_(v)
   heights={};scores={}
   for arm,st in plans.items():
    torch.manual_seed(2026126802+start)
    z=model.generate(caps,l//4,18,1,geometry=gc.reshape(-1,12),contact_states=st)
    yy=ae.decode_for_valid_lengths(z,l//4)
    yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
    heights[arm]=low_height(yy,l,m,sd,gc)
    sim=torch.nn.functional.cosine_similarity(clip.encode_motion((yy*sd+m-em)/es,l),clip.encode_text(caps))
    _,mov=observations(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),ref.cpu(),sc)
    ext=metrics(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),ref.cpu())
    scores[arm]=[dict(**v,penetration_max_m=e['penetration_max_m'],event_error_s=e['event_error_s'],text_cosine=float(c)) for v,e,c in zip(mov,ext,sim.cpu())]
   for i in range(len(rr)):
    target=(plans['tilted'][i]==0).float()-(plans['native'][i]==0).float()
    dh=heights['tilted'][i]-heights['native'][i];changed=target!=0
    batch[i][name]=dict(response_m=float((dh*target).sum()/target.square().sum()) if changed.any() else None,
      unchanged_rms_m=float(dh[~changed].square().mean().sqrt()) if (~changed).any() else None,
      **{arm:{k:scores[arm][i][k] for k in ('stick_cm_s','root_travel_m','swing_speed','penetration_max_m','event_error_s','text_cosine')} for arm in plans})
  records.extend(batch);print('processed',len(records),'/',len(rrall),flush=True)
 out={}
 for k in ('response_m','unchanged_rms_m'):
  out[k]=ci([r['repair'][k]-r['baseline'][k] for r in records if r['repair'][k] is not None and r['baseline'][k] is not None])
 for arm in ('native','tilted'):
  out[arm]={}
  for k in ('stick_cm_s','root_travel_m','swing_speed','penetration_max_m','event_error_s','text_cosine'):
   out[arm][k]=ci([r['repair'][arm][k]-r['baseline'][arm][k] for r in records
     if r['repair'][arm][k] is not None and r['baseline'][arm][k] is not None])
 dump(HERE/'results/shared_head_loading_transfer.json',dict(n=len(records),paired=out,records=records,
  scope='Matched 40-frame native generation with common random noise and independent loading-prior tilt. Scores use fixed baseline posterior paths; response measures signed support height change. Development only.'))
 print(json.dumps(out),flush=True)
if __name__=='__main__':main()
