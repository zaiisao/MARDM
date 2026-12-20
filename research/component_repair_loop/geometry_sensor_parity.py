"""Check whether recomputed posterior factors reproduce the cached sensor readout."""
from common import *
from sensor_calibration import UP,PROMPTS,scores
from contact_loading_readout import features
from diagnostics.components import text_encoder,encode
from models.foot_contact.inference import feet_from_world_joints
from scipy.special import expit

@torch.inference_mode()
def main():
 sys.path.insert(0,str(UP));import anim,data
 d=device();post=baseline.models(d,generator=False);clip=text_encoder(d)
 manifest=read(STORE/'sensor_confirmation_manifest.json')
 cached=dict(np.load(STORE/'sensor_confirmation.npz'))
 w=dict(np.load(STORE/'contact_loading_readout.npz'))
 paths={s:{p.stem:p for p in data.Subject.from_id(s).preprocessed_files()} for s in sorted({r['subject'] for r in manifest})}
 errs={k:[] for k in ('init','prior','frame','velocity')};prob=[];results=[]
 for start in range(0,len(manifest),4):
  rr=manifest[start:start+4];aa=[];tt=[]
  for r in rr:
   path=paths[r['subject']][r['sequence']];assert sha(path)==r['sha256']
   item=torch.load(path,map_location='cpu',weights_only=False)
   sl=slice(r['start']*5,(r['start']+40)*5,5)
   xyz=anim.FK(item['angles'][sl],item['skeleton'],item['trajectory'][sl],data.TOPOLOGY)
   xyz=torch.stack((-xyz[...,1],xyz[...,2],xyz[...,0]),-1).to(d)
   j=torch.zeros(1,40,22,3,device=d)
   j[0,:,7]=xyz[:,21];j[0,:,10]=xyz[:,22];j[0,:,8]=xyz[:,17];j[0,:,11]=xyz[:,18]
   a,t,_=feet_from_world_joints(j);aa.append(a.reshape(2,40,3));tt.append(t.reshape(2,40,3))
  a=torch.cat(aa);t=torch.cat(tt);side=torch.arange(2,device=d).repeat(len(rr))
  lens=torch.full((len(side),),40,device=d,dtype=torch.long)
  txt=encode(clip,[PROMPTS[r['category']] for r in rr],d).repeat_interleave(2,0)
  g,_=post.geometry_encoder(a,t,lens,side)
  frame,vel=post.compatibility(a,t,g,lens);ini,prior=post.contact_prior(txt,g,side,40)
  z={}
  for k,v in [('init',ini),('prior',prior),('frame',frame),('velocity',vel)]:
   arr=v.cpu().reshape(len(rr),2,*v.shape[1:]).numpy();z[k]=arr
   delta=np.abs(arr-cached[k][start:start+len(rr)])
   errs[k].extend(delta.reshape(len(rr),-1).max(1).tolist())
  z['truth']=cached['truth'][start:start+len(rr)]
  old={k:v[start:start+len(rr)] for k,v in cached.items()}
  def predict(obj):
   f=features(obj)
   return expit(((f-w['mean'])/w['scale'])@w['coef']+w['intercept']).clip(1e-6,1-1e-6)
  p=predict(z);q=predict(old)
  prob.extend(np.abs(p-q).reshape(len(rr),-1).mean(1).tolist())
  results.extend(dict(subject=r['subject'],sequence=r['sequence'],fresh=scores(u,y),cached=scores(v,y))
    for r,u,v,y in zip(rr,p,q,z['truth']))
 groups={}
 for r in results:groups.setdefault((r['subject'],r['sequence']),[]).append(r)
 dif={k:ci([np.mean([r['fresh'][k]-r['cached'][k] for r in rs]) for rs in groups.values()]) for k in ('f1','brier','log_loss')}
 out=dict(n_sequences=len(groups),n_windows=len(results),factor_max={k:float(max(v)) for k,v in errs.items()},
  factor_window_max_mean={k:float(np.mean(v)) for k,v in errs.items()},
  probability_mean_absolute=ci(prob),paired_fresh_minus_cached=dif,
  scope='Recomputed posterior-mean geometry versus original sensor cache; identical source windows. Binary readout only, three previously inspected subjects.')
 dump(HERE/'results/geometry_sensor_parity.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
