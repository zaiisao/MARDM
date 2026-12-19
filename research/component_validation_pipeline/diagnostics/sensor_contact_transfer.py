"""Cross-domain binary loading validation on official held-out UnderPressure windows.

UnderPressure is an InterDigital product. See its license and Mourot et al. (2022),
https://doi.org/10.1111/cgf.14635. No regional or seven-state ground truth is inferred.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from cv_stats import ci
from diagnostics.components import text_encoder,encode
from models.foot_contact.inference import feet_from_world_joints,posterior_contact_marginals
from models.foot_contact.chain import chain_marginals

UP=Path('/disk4/jaehoon/physmard_sensor_research/UnderPressure')
WINDOWS=Path('/disk4/jaehoon/physmard_sensor_research/evaluations/b6_multilevel_underpressure_windows.json')
def score(p,y):
 p=np.clip(p,1e-6,1-1e-6);z=p>=.5;y=y.astype(bool)
 tp=int((z&y).sum());fp=int((z&~y).sum());fn=int((~z&y).sum())
 return dict(f1=2*tp/max(1,2*tp+fp+fn),precision=tp/max(1,tp+fp),
  recall=tp/max(1,tp+fn),brier=float(((p-y)**2).mean()),
  log_loss=float(-(y*np.log(p)+(~y)*np.log1p(-p)).mean()),
  tp=tp,fp=fp,fn=fn,tn=int((~z&~y).sum()))
@torch.inference_mode()
def main():
 sys.path.insert(0,str(UP));import anim,data
 device=seed_device();post=models(device,generator=False);clip=text_encoder(device)
 manifest=json.loads(WINDOWS.read_text());rows=manifest['rows'];out=[];cache={}
 prompts={'stairs':'A person climbs stairs.','running':'A person runs forward.',
  'walking':'A person walks forward.','hopping_jumping':'A person jumps.',
  'stationary_other':'A person moves in place.'}
 for i,r in enumerate(rows):
  sid,seq,start=r['subject'],r['sequence'],r['start_frame_20hz']
  key=(sid,seq)
  if key not in cache:
   paths={p.stem:p for p in data.Subject.from_id(sid).preprocessed_files()}
   item=torch.load(paths[seq],map_location='cpu',weights_only=False)
   xyz=anim.FK(item['angles'],item['skeleton'],item['trajectory'],data.TOPOLOGY)[::5]
   xyz=torch.stack((-xyz[...,1],xyz[...,2],xyz[...,0]),-1)
   cache[key]=(xyz,item['contacts'][::5].any(dim=1).numpy(),sha(paths[seq]))
  xyz,ref,digest=cache[key];stop=start+r['frames'];z=xyz[start:stop]
  j=torch.zeros(1,len(z),22,3,device=device);z=z.to(device)
  j[0,:,7]=z[:,21];j[0,:,10]=z[:,22];j[0,:,8]=z[:,17];j[0,:,11]=z[:,18]
  a,t,side=feet_from_world_joints(j);a=a.reshape(2,len(z),3);t=t.reshape_as(a)
  lengths=torch.full((2,),len(z),device=device,dtype=torch.long)
  txt=encode(clip,[prompts.get(r['activity'],prompts['stationary_other'])],device).repeat_interleave(2,0)
  mu,_=post.geometry_encoder(a,t,lengths,side)
  gam,_=posterior_contact_marginals(post,a,t,mu,lengths,txt,side)
  frame,edge=post.compatibility(a,t,mu,lengths)
  # Remove temporal prior while retaining the physical velocity factors.
  zero_i=torch.zeros(2,7,device=device);zero_e=torch.zeros(2,len(z)-1,7,7,device=device)
  physical,_=chain_marginals(zero_i,frame,edge,lengths)
  init,prior=post.contact_prior(txt,mu,side,len(z))
  prior_g,_=chain_marginals(init,torch.zeros_like(frame),prior,lengths)
  for name,g in [('full',gam),('physical_only',physical),('prior_only',prior_g)]:
   p=g[...,1:].sum(-1).T.cpu().numpy()
   out.append(dict(subject=sid,sequence=seq,start=start,activity=r['activity'],
    source_sha256=digest,method=name,**score(p,ref[start:stop])))
  if i%20==0:print('sensor',i,'/',len(rows),flush=True)
 summary={}
 for method in ('full','physical_only','prior_only'):
  rr=[r for r in out if r['method']==method]
  # Average windows within source sequence before the source-level bootstrap.
  groups={}
  for r in rr:groups.setdefault((r['subject'],r['sequence']),[]).append(r)
  summary[method]={k:ci([np.mean([x[k] for x in v]) for v in groups.values()])
   for k in ('f1','precision','recall','brier','log_loss')}
  summary[method]['sequences']=len(groups)
 dump(STORE/'sensor_contact_transfer_cases.json',out)
 dump(HERE/'results'/'sensor_contact_transfer.json',dict(summary=summary,windows=len(rows),
  window_manifest_sha256=sha(WINDOWS),subjects=['S8','S9','S10'],
  scope='Cross-domain screening using official held-out UnderPressure insole binary loading labels. Xsens ankle/toe landmarks are approximate HumanML analogues, geometry is posterior mean, and text is coarse activity metadata. No stick/slide or anatomical-state truth. Sequence bootstrap does not capture subject uncertainty (three subjects).'))
 dump(STORE/'sensor_contact_transfer_complete.json',dict(windows=len(rows)))
if __name__=='__main__':main()
