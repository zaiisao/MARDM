"""Binary-loading calibration of one posterior likelihood temperature.

UnderPressure is an InterDigital product. See Mourot et al. (2022),
doi:10.1111/cgf.14635 and the source license. No seven-state labels are invented.
"""
from common import *
from diagnostics.components import text_encoder,encode
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.chain import chain_marginals
import argparse,math
UP=Path('/disk4/jaehoon/physmard_sensor_research/UnderPressure')
PROMPTS={'stairs':'A person climbs stairs.','running':'A person runs forward.',
 'walking':'A person walks forward.','hopping_jumping':'A person jumps.',
 'stationary_other':'A person moves in place.'}
def category(seq):
 if 'stair' in seq.lower():return 'stairs'
 if seq.startswith('Jog'):return 'running'
 if seq.startswith(('Hop','Jump')):return 'hopping_jumping'
 if seq.startswith('Walk'):return 'walking'
 return 'stationary_other'
@torch.inference_mode()
def extract(split):
 f=STORE/f'sensor_{split}.npz'
 if f.exists():return
 sys.path.insert(0,str(UP));import anim,data
 d=device();post=baseline.models(d,generator=False);clip=text_encoder(d)
 subjects={'train':range(1,7),'development':[7],'confirmation':[8,9,10]}[split]
 rows=[];arr={k:[] for k in ('init','prior','frame','velocity','truth')}
 for sid in subjects:
  for path in sorted(data.Subject.from_id(f'S{sid}').preprocessed_files()):
   item=torch.load(path,map_location='cpu',weights_only=False)
   n=(len(item['angles'])+4)//5
   if n<40:continue
   cat=category(path.stem)
   starts=sorted({max(0,(n-40)//2)}|({0,max(0,n-40)} if cat=='stairs' else set()))
   for start in starts:
    # Subsample before FK to retain the original 20Hz alignment.
    sl=slice(start*5,(start+40)*5,5)
    xyz=anim.FK(item['angles'][sl],item['skeleton'],item['trajectory'][sl],data.TOPOLOGY)
    xyz=torch.stack((-xyz[...,1],xyz[...,2],xyz[...,0]),-1).to(d)
    j=torch.zeros(1,40,22,3,device=d)
    j[0,:,7]=xyz[:,21];j[0,:,10]=xyz[:,22];j[0,:,8]=xyz[:,17];j[0,:,11]=xyz[:,18]
    a,t,side=feet_from_world_joints(j);a=a.reshape(2,40,3);t=t.reshape_as(a)
    lens=torch.full((2,),40,device=d,dtype=torch.long)
    txt=encode(clip,[PROMPTS[cat]],d).repeat_interleave(2,0)
    g,_=post.geometry_encoder(a,t,lens,side)
    frame,vel=post.compatibility(a,t,g,lens);init,prior=post.contact_prior(txt,g,side,40)
    truth=item['contacts'][sl].any(dim=1).T.float()
    for k,v in zip(arr,(init,prior,frame,vel,truth)):arr[k].append(v.cpu().numpy())
    rows.append(dict(subject=f'S{sid}',sequence=path.stem,start=start,category=cat,sha256=sha(path)))
   print(split,sid,path.stem,flush=True)
 np.savez_compressed(f,**{k:np.stack(v) for k,v in arr.items()})
 dump(STORE/f'sensor_{split}_manifest.json',rows)
def probabilities(z,ix,tau,dev):
 init,prior,frame,vel=[torch.tensor(z[k][ix],device=dev).flatten(0,1) for k in ('init','prior','frame','velocity')]
 lengths=torch.full((len(init),),40,device=dev,dtype=torch.long)
 gamma,_=chain_marginals(init,frame*tau,prior+vel*tau,lengths)
 return gamma[...,1:].sum(-1).reshape(-1,2,40).clamp(1e-6,1-1e-6)
def fit():
 d=device();z=dict(np.load(STORE/'sensor_train.npz'));n=len(z['truth'])
 raw=torch.tensor(2.,device=d,requires_grad=True)
 opt=torch.optim.LBFGS([raw],max_iter=25,line_search_fn='strong_wolfe')
 def closure():
  opt.zero_grad();tau=.01+.99*raw.sigmoid();total=0.
  for start in range(0,n,32):
   ix=slice(start,min(start+32,n));p=probabilities(z,ix,tau,d)
   y=torch.tensor(z['truth'][ix],device=d)
   loss=torch.nn.functional.binary_cross_entropy(p,y,reduction='sum')/(n*80)
   loss.backward(retain_graph=True);total+=float(loss.detach())
  return torch.tensor(total,device=d)
 opt.step(closure)
 tau=float((.01+.99*raw.sigmoid()).detach())
 dump(STORE/'sensor_fit.json',dict(temperature=tau,method='binary marginal BCE; observation factors scaled, prior unchanged',
  training_subjects=['S1','S2','S3','S4','S5','S6']))
def scores(p,y):
 z=p>=.5;y=y.astype(bool);tp=(z&y).sum();fp=(z&~y).sum();fn=(~z&y).sum()
 return dict(f1=float(2*tp/max(1,2*tp+fp+fn)),brier=float(((p-y)**2).mean()),
  log_loss=float(-(y*np.log(p)+(~y)*np.log1p(-p)).mean()))
@torch.inference_mode()
def evaluate(split):
 d=device();z=dict(np.load(STORE/f'sensor_{split}.npz'));rows=read(STORE/f'sensor_{split}_manifest.json')
 tau=read(STORE/'sensor_fit.json')['temperature'];allp={}
 for name,v in [('baseline',1.),('calibrated',tau)]:
  allp[name]=np.concatenate([probabilities(z,slice(i,i+32),v,d).cpu().numpy() for i in range(0,len(rows),32)])
 groups={}
 for i,r in enumerate(rows):groups.setdefault((r['subject'],r['sequence']),[]).append(i)
 per=[]
 for (subject,seq),ix in groups.items():
  per.append(dict(subject=subject,sequence=seq,**{name:{k:float(np.mean([scores(p[i],z['truth'][i])[k] for i in ix]))
   for k in ('f1','brier','log_loss')} for name,p in allp.items()}))
 result=dict(split=split,sequences=len(per),subjects=sorted({r['subject'] for r in per}),
  baseline={k:ci([r['baseline'][k] for r in per]) for k in ('f1','brier','log_loss')},
  calibrated={k:ci([r['calibrated'][k] for r in per]) for k in ('f1','brier','log_loss')},
  paired={k:ci([r['calibrated'][k]-r['baseline'][k] for r in per]) for k in ('f1','brier','log_loss')},
  scope='Sequence bootstrap; subject count is small. Approximate Xsens landmarks and coarse text. Binary loading only.')
 dump(STORE/f'sensor_{split}_cases.json',per);dump(HERE/f'results/sensor_{split}.json',result)
 print(json.dumps(result['paired']),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','fit','evaluate']);p.add_argument('--split',default='train');a=p.parse_args()
 if a.stage=='extract':extract(a.split)
 elif a.stage=='fit':fit()
 else:evaluate(a.split)
if __name__=='__main__':main()
