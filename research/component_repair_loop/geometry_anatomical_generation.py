"""Matched native generation with fixed SMPL, learned prior and posterior geometry."""
from common import *
from generator import setup
from cv_stats import sample_chain
from physical import observations,NAMES
from diagnostics.motion_metrics import metrics
from utils.evaluators import MotionCLIP
import argparse

@torch.inference_mode()
def main(split,n,which="P0"):
 d=device();model,post,ae=baseline.models(d,which)
 rows=(read(HERE/'manifests/physical_confirmation_K.json')['rows'][:n] if split=='confirmation_K' else read(HERE/'manifests/splits.json')['splits'][split][:n])
 sc=read(baseline.STORE/'scales_64.json')
 fixed_paths=None if split=='confirmation_K' else dict(np.load(STORE/f'contact_{split}.npz'))['paths'][:n]
 clip=MotionCLIP(67)
 ck='/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar'
 clip.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['contrast_model'])
 clip.to(d).eval().requires_grad_(False)
 basepath=ROOT/'research/component_validation_pipeline/manifests'
 em=torch.tensor(read(basepath/'eval_mean.json'),device=d).float()
 es=torch.tensor(read(basepath/'eval_std.json'),device=d).float()
 tag='' if which=='P0' else '_'+which
 folder=STORE/f'geometry_anatomical_generation_{split}_{n}{tag}';folder.mkdir(exist_ok=True)
 records=[]
 for start in range(0,len(rows),4):
  dest=folder/f'{start:04d}.json'
  if dest.exists():records.extend(read(dest));continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  text=model.encode_text(caps).repeat_interleave(2,0)
  enc=post.geometry_encoder
  qm,qc=enc(a,t,fl,side);pm,pc=post.geometry_population(text,side)
  am=enc.anatomical_mean[side];ac=enc.anatomical_chol[side]
  rng=torch.Generator(device=d).manual_seed(202612205500+start)
  eps=torch.randn(am.shape,device=d,generator=rng)
  geoms={k:mu+(ch@eps[...,None]).squeeze(-1) for k,mu,ch in [('SMPL',am,ac),('prior',pm,pc),('posterior',qm,qc)]}
  if fixed_paths is not None:
   fixed=torch.tensor(fixed_paths[start:start+len(rr)],device=d).long()
  else:
   frame,edge_ll=post.compatibility(a,t,qm,fl)
   ini,edge=post.contact_prior(text,qm,side,196)
   fixed=sample_chain(ini.cpu(),frame.cpu(),(edge+edge_ll).cpu(),fl.cpu(),1,
    torch.Generator().manual_seed(202612205503+start))[0].reshape(len(rr),2,196).to(d)
  result={}
  for geom,g in geoms.items():
   ini,edge=post.contact_prior(text,g,side,196)
   crng=torch.Generator().manual_seed(202612205501+start)
   sampled=sample_chain(ini.cpu(),torch.zeros(len(side),196,7),edge.cpu(),fl.cpu(),1,crng)[0].reshape(len(rr),2,196).to(d)
   for mode,st in [('fixed',fixed),('conditional',sampled)]:
    torch.manual_seed(202612205502+start)
    lat=model.generate(caps,l//4,18,1,geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())])
    yy=ae.decode_for_valid_lengths(lat,l//4)
    yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
    sim=torch.nn.functional.cosine_similarity(clip.encode_motion((yy*sd+m-em)/es,l),clip.encode_text(caps))
    levels={}
    for label,gg in [('own',g),('anatomical',geoms['SMPL'])]:
     vals,mov=observations(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gg.reshape(-1,2,6).cpu(),st.cpu(),sc)
     extra=metrics(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gg.reshape(-1,2,6).cpu(),st.cpu())
     rows_out=[]
     for i,(v,e) in enumerate(zip(mov,extra)):
      residual={}
      vv=vals[vals[:,0]==i]
      for code,name in enumerate(NAMES):
       z=vv[vv[:,1]==code]
       residual[name]=float((.5*((z[:,3]-z[:,4])/z[:,5])**2+np.log(z[:,5]*np.sqrt(2*np.pi))).mean()) if len(z) else None
      rows_out.append(dict(**v,**e,text_cosine=float(sim[i]),residual_nll=residual))
     levels[label]=rows_out
    result[geom+'_'+mode]=levels
  batch=[dict(id=r['source_id'],arms={k:{lv:v[i] for lv,v in levels.items()} for k,levels in result.items()}) for i,r in enumerate(rr)]
  dump(dest,batch);records.extend(batch);print(split,start+len(rr),'/',len(rows),flush=True)
 keys=['stick_cm_s','episode_cm','contact_height','penetration_max_m','event_error_s','event_f1_100ms',
  'root_travel_m','swing_speed','body_speed','jerk','text_cosine','cancellation']
 arms=list(records[0]['arms']);out={}
 for arm in arms:
  out[arm]={}
  for level in ('own','anatomical'):
   out[arm][level]={k:ci([r['arms'][arm][level].get(k) for r in records if r['arms'][arm][level].get(k) is not None]) for k in keys}
   out[arm][level]['residual_nll']={k:ci([r['arms'][arm][level]['residual_nll'][k] for r in records if r['arms'][arm][level]['residual_nll'][k] is not None]) for k in NAMES}
 pairs={}
 for mode in ('fixed','conditional'):
  for a,b in [('prior','SMPL'),('posterior','SMPL'),('posterior','prior')]:
   aa=a+'_'+mode;bb=b+'_'+mode
   pairs[aa+'-minus-'+bb]={}
   for level in ('own','anatomical'):
    p={}
    for k in keys:
     p[k]=ci([r['arms'][aa][level][k]-r['arms'][bb][level][k] for r in records
      if r['arms'][aa][level].get(k) is not None and r['arms'][bb][level].get(k) is not None])
    for k in NAMES:
     p['nll_'+k]=ci([r['arms'][aa][level]['residual_nll'][k]-r['arms'][bb][level]['residual_nll'][k] for r in records
      if r['arms'][aa][level]['residual_nll'][k] is not None and r['arms'][bb][level]['residual_nll'][k] is not None])
    pairs[aa+'-minus-'+bb][level]=p
 result=dict(n=len(records),split=split,model=which,levels=out,paired=pairs,
  scope='Native DDPM MAR18 CFG1. Fixed recorded-motion FFBS paths are model-derived. Conditional paths use the frozen P3 internal contact prior. Common Gaussian geometry noise and sampling seeds. Anatomical evaluation uses the same SMPL draw for all arms; own uses supplied geometry. NLL is a virtual-factor score, not a normalized motion likelihood.')
 dump(HERE/f'results/geometry_anatomical_generation_{split}_{n}{tag}.json',result)
 print(json.dumps({k:v['anatomical']['stick_cm_s'] for k,v in pairs.items()}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--split',default='development');p.add_argument('--n',type=int,default=24);p.add_argument('--model',choices=['P0','J3'],default='P0');a=p.parse_args();main(a.split,a.n,a.model)
