"""Fit one bounded ground-reference nuisance parameter using training loading labels."""
from common import *
from sensor_calibration import UP,PROMPTS,scores
from contact_loading_readout import features
from diagnostics.components import text_encoder,encode
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.chain import chain_marginals
from scipy.special import expit
import argparse

@torch.inference_mode()
def extract(split):
 dest=STORE/f'geometry_ground_loading_{split}.pt'
 if dest.exists():return
 sys.path.insert(0,str(UP));import anim,data
 d=device();post=baseline.models(d,generator=False);enc=post.geometry_encoder;clip=text_encoder(d)
 manifest=read(STORE/f'sensor_{split}_manifest.json');cached=dict(np.load(STORE/f'sensor_{split}.npz'))
 paths={s:{p.stem:p for p in data.Subject.from_id(s).preprocessed_files()} for s in {r['subject'] for r in manifest}}
 arrays={k:[] for k in ('init','frame','edge','prior','height','target','sigma','truth')}
 sc=post.scales();states=torch.arange(7,device=d)
 for start in range(0,len(manifest),4):
  rr=manifest[start:start+4];aa=[];tt=[]
  for r in rr:
   path=paths[r['subject']][r['sequence']];assert sha(path)==r['sha256']
   item=torch.load(path,map_location='cpu',weights_only=False)
   sl=slice(r['start']*5,(r['start']+40)*5,5)
   xyz=anim.FK(item['angles'][sl],item['skeleton'],item['trajectory'][sl],data.TOPOLOGY)
   xyz=torch.stack((-xyz[...,1],xyz[...,2],xyz[...,0]),-1).to(d)
   j=torch.zeros(1,40,22,3,device=d);j[0,:,7]=xyz[:,21];j[0,:,10]=xyz[:,22];j[0,:,8]=xyz[:,17];j[0,:,11]=xyz[:,18]
   a,t,_=feet_from_world_joints(j);aa.append(a.reshape(2,40,3));tt.append(t.reshape(2,40,3))
  a=torch.cat(aa);t=torch.cat(tt);b=len(a);side=torch.arange(2,device=d).repeat(len(rr))
  lens=torch.full((b,),40,device=d,dtype=torch.long)
  text=encode(clip,[PROMPTS[r['category']] for r in rr],d).repeat_interleave(2,0)
  g=enc.anatomical_mean[side];frame,vel=post.compatibility(a,t,g,lens);init,prior=post.contact_prior(text,g,side,40)
  pts=support_point_positions(a,t,g);ids=torch.tensor([1,1,1,1,1,2,2],device=d)
  h=pts[...,1][:,:,ids]
  target=torch.where(states==0,sc['air_height_mean'],0.)
  sigma=torch.where(states==0,sc['air_height_sd'],sc['contact_height_sd'])
  for k,v in zip(arrays,(init,frame,prior+vel,prior,h,target.expand_as(h),sigma.expand_as(h),
                          torch.tensor(cached['truth'][start:start+len(rr)],device=d).reshape(b,40))):
   arrays[k].append(v.cpu())
 torch.save({k:torch.cat(v) for k,v in arrays.items()},dest)
 print(split,'cached',len(manifest),'clips',flush=True)

def load(split,d):
 return {k:v.to(d).double() for k,v in torch.load(STORE/f'geometry_ground_loading_{split}.pt',map_location='cpu',weights_only=True).items()}
def odds(z,offset):
 fr=z['frame']+offset*(z['height']-z['target'])/z['sigma'].square()-offset.square()/(2*z['sigma'].square())
 l=torch.full((len(fr),),40,device=fr.device,dtype=torch.long)
 gamma,_=chain_marginals(z['init'],fr,z['edge'],l)
 return gamma[...,1:].sum(-1).clamp(1e-8,1-1e-8),fr

def fit():
 d=device();z=load('train',d);raw=torch.tensor(0.,device=d,dtype=torch.float64,requires_grad=True)
 opt=torch.optim.LBFGS([raw],max_iter=30,line_search_fn='strong_wolfe',tolerance_grad=1e-8)
 hist=[]
 def closure():
  opt.zero_grad();total=0.
  for start in range(0,len(z['init']),64):
   zz={k:v[start:start+64] for k,v in z.items() if k not in ('target','sigma')}
   zz['target']=z['target'][start:start+64];zz['sigma']=z['sigma'][start:start+64]
   # The offset graph is reconstructed for each batch.
   offset=.05*raw.tanh()
   p,_=odds(zz,offset)
   loss=torch.nn.functional.binary_cross_entropy(p,zz['truth'],reduction='sum')/z['truth'].numel()
   loss.backward();total+=float(loss.detach())
  hist.append([float(.05*raw.detach().tanh()),total])
  return torch.tensor(total,device=d,dtype=torch.float64)
 opt.step(closure)
 offset=float(.05*raw.detach().tanh())
 dump(HERE/'results/geometry_ground_loading_fit.json',dict(offset_m=offset,history=hist,
  train_sha256=sha(STORE/'geometry_ground_loading_train.pt'),scope='Single train-only offset; physical scales unchanged.'))
 print('offset_m',offset,flush=True)

@torch.inference_mode()
def evaluate(split):
 d=device();z=load(split,d);off=read(HERE/'results/geometry_ground_loading_fit.json')['offset_m']
 w=dict(np.load(STORE/'contact_loading_readout.npz'));manifest=read(STORE/f'sensor_{split}_manifest.json')
 predictions={}
 for label,delta in [('anatomy',0.),('offset',off)]:
  arr={'raw':[],'readout':[]}
  for start in range(0,len(z['init']),64):
   zz={k:v[start:start+64] for k,v in z.items()};p,fr=odds(zz,torch.tensor(delta,device=d,dtype=torch.float64))
   # Readout uses the same feature contract as the original frozen model.
   l=torch.full((len(fr),),40,device=d,dtype=torch.long)
   prior_edge=zz['edge'] # exact prior + physical velocity are cached together
   # Recover prior-only features from the separately cached prior if available.
   # This is stored explicitly by extract to preserve the original readout contract.
   prior=zz['prior']
   gamma,_=chain_marginals(zz['init'],torch.zeros_like(fr),prior,l)
   prior_odds=torch.logit(gamma[...,1:].sum(-1).clamp(1e-7,1-1e-7))
   frame_odds=torch.logsumexp(fr[...,1:],-1)-fr[...,0]
   f=torch.stack((torch.logit(p),prior_odds,frame_odds),-1).clamp(-20,20).cpu().numpy()
   prob=expit(((f-w['mean'])/w['scale'])@w['coef']+w['intercept'])
   arr['raw'].append(p.cpu().numpy());arr['readout'].append(prob)
  for k,v in arr.items():predictions[label+'_'+k]=np.concatenate(v).reshape(-1,2,40)
 truth=z['truth'].cpu().numpy().reshape(-1,2,40)
 groups={}
 for i,r in enumerate(manifest):groups.setdefault((r['subject'],r['sequence']),[]).append(i)
 per={}
 for k,p in predictions.items():
  per[k]=[]
  for (sub,seq),ix in groups.items():
   v=[scores(p[i].clip(1e-6,1-1e-6),truth[i]) for i in ix]
   per[k].append(dict(subject=sub,sequence=seq,**{m:float(np.mean([a[m] for a in v])) for m in v[0]}))
 keys=('f1','brier','log_loss')
 paired={r:{k:ci([a[k]-b[k] for a,b in zip(per['offset_'+r],per['anatomy_'+r])]) for k in keys} for r in ('raw','readout')}
 subject={r:{k:{s:float(np.mean([a[k]-b[k] for a,b in zip(per['offset_'+r],per['anatomy_'+r]) if a['subject']==s]))
   for s in sorted({x['subject'] for x in manifest})} for k in keys} for r in ('raw','readout')}
 out=dict(split=split,offset_m=off,n_sequences=len(groups),paired=paired,subject_effects=subject,
  levels={k:{m:ci([r[m] for r in v]) for m in keys} for k,v in per.items()},
  scope='Frozen scalar on official split, sequence bootstrap within subjects. Compare learned prior separately in geometry_sensor results. No anatomical or seven-state truth.')
 dump(STORE/f'geometry_ground_loading_{split}_cases.json',per);dump(HERE/f'results/geometry_ground_loading_{split}.json',out)
 print(json.dumps(paired),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','fit','evaluate']);p.add_argument('--split',default='development');a=p.parse_args()
 extract(a.split) if a.stage=='extract' else fit() if a.stage=='fit' else evaluate(a.split)
