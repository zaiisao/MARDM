"""Fit a motion-only ground-reference estimator on official training subjects."""
from common import *
from sensor_calibration import UP,scores
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.chain import chain_marginals
from torch.distributions import Normal
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import argparse

@torch.inference_mode()
def extract(split):
 sys.path.insert(0,str(UP));import anim,data
 d=device();post=baseline.models(d,generator=False)
 manifest=read(STORE/f'sensor_{split}_manifest.json')
 paths={s:{p.stem:p for p in data.Subject.from_id(s).preprocessed_files()} for s in {r['subject'] for r in manifest}}
 out=[]
 for i in range(0,len(manifest),4):
  rr=manifest[i:i+4];aa=[];tt=[]
  for r in rr:
   path=paths[r['subject']][r['sequence']];assert sha(path)==r['sha256']
   item=torch.load(path,map_location='cpu',weights_only=False);sl=slice(r['start']*5,(r['start']+40)*5,5)
   xyz=anim.FK(item['angles'][sl],item['skeleton'],item['trajectory'][sl],data.TOPOLOGY)
   xyz=torch.stack((-xyz[...,1],xyz[...,2],xyz[...,0]),-1).to(d)
   j=torch.zeros(1,40,22,3,device=d)
   j[0,:,7]=xyz[:,21];j[0,:,10]=xyz[:,22];j[0,:,8]=xyz[:,17];j[0,:,11]=xyz[:,18]
   a,t,_=feet_from_world_joints(j);aa.append(a.reshape(2,40,3));tt.append(t.reshape(2,40,3))
  a=torch.cat(aa);t=torch.cat(tt);n=len(a);length=torch.full((n,),40,device=d)
  side=torch.arange(2,device=d).repeat(len(rr));g,_=post.geometry_encoder(a,t,length,side)
  pts=support_point_positions(a,t,g);ids=torch.tensor([1,1,1,1,1,2,2],device=d)
  out.append(pts[...,1][:,:,ids].reshape(len(rr),2,40,7).cpu())
 torch.save(torch.cat(out),STORE/f'contact_ground_heights_{split}.pt')
 print('extracted',split,len(manifest),flush=True)

def features(h):
 floor=h[...,1:].amin(-1)
 flat=floor.reshape(len(h),-1)
 qs=torch.quantile(flat,torch.tensor([0.,.05,.25,.5,.75,.95,1.]),dim=1).T
 base=qs[:,1];rel=qs-base[:,None]
 foot=floor.median(-1).values-base[:,None]
 slope=(floor[:,:,-5:].mean(-1)-floor[:,:,:5].mean(-1))
 return torch.cat((rel,foot.sort(-1).values,slope.abs().sort(-1).values),-1),base

def fit():
 h=torch.load(STORE/'contact_ground_heights_train.pt',weights_only=True)
 z=np.load(STORE/'sensor_train.npz');truth=torch.tensor(z['truth']).bool()
 x,base=features(h);floor=h[...,1:].amin(-1)
 target=torch.stack([floor[i][truth[i]].median() if truth[i].any() else base[i] for i in range(len(h))])-base
 scaler=StandardScaler().fit(x.numpy());reg=Ridge(alpha=1.).fit(scaler.transform(x.numpy()),target.numpy())
 out=dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=reg.coef_.tolist(),
  intercept=float(reg.intercept_),scope='Official training subjects, fixed ridge predicting label-derived loaded-height median relative to q05.')
 dump(HERE/'repairs/contact_ground_reference_v1.json',out)
 dump(HERE/'results/contact_ground_reference_fit.json',dict(n=len(h),alpha=1.,training_subjects=['S1','S2','S3','S4','S5','S6']))
 print('fit',len(h),flush=True)

@torch.inference_mode()
def evaluate(split):
 torch.set_num_threads(2);h=torch.load(STORE/f'contact_ground_heights_{split}.pt',weights_only=True)
 z=dict(np.load(STORE/f'sensor_{split}.npz'));truth=torch.tensor(z['truth']).bool()
 w=read(HERE/'repairs/contact_ground_reference_v1.json');x,base=features(h)
 delta=((x-torch.tensor(w['mean']))/torch.tensor(w['scale']))@torch.tensor(w['coef'])+w['intercept']
 floor=h[...,1:].amin(-1)
 pred=(base+delta).clamp(floor.amin((1,2)),floor.amax((1,2))).float()
 oracle=torch.stack([floor[i][truth[i]].median() if truth[i].any() else base[i] for i in range(len(h))])
 a,fr,pr,vel=[torch.tensor(z[k]).flatten(0,1) for k in ('init','frame','prior','velocity')]
 hh=h.flatten(0,1);n=len(a);state=torch.arange(7);sc=read(HERE/'results/contact_ground_reference_scales.json') if (HERE/'results/contact_ground_reference_scales.json').exists() else None

 # Use the frozen physical scales exactly as loaded from the P3 checkpoint.
 post=baseline.models(torch.device('cpu'),generator=False);sc=post.scales()
 old=torch.where((state==0)[None,None],Normal(sc['air_height_mean'],sc['air_height_sd']).log_prob(hh),
  Normal(0.,sc['contact_height_sd']).log_prob(hh))
 predictions={}
 for name,offset in [('original',torch.zeros_like(base)),('q05',base),('fitted',pred),('oracle',oracle)]:
  v=hh-offset.repeat_interleave(2)[:,None,None]
  new=torch.where((state==0)[None,None],Normal(sc['air_height_mean'],sc['air_height_sd']).log_prob(v),
   Normal(0.,sc['contact_height_sd']).log_prob(v))
  gamma,_=chain_marginals(a,fr-old+new,pr+vel,torch.full((n,),40))
  predictions[name]=gamma[...,1:].sum(-1).clamp(1e-6,1-1e-6).reshape(-1,2,40).numpy()
 manifest=read(STORE/f'sensor_{split}_manifest.json');groups={}
 for i,r in enumerate(manifest):groups.setdefault((r['subject'],r['sequence']),[]).append(i)
 rows=[]
 for (subject,seq),ix in groups.items():
  values={}
  for name,p in predictions.items():
   vals=[scores(p[i],truth[i].numpy()) for i in ix]
   values[name]={k:float(np.mean([v[k] for v in vals])) for k in vals[0]}
  rows.append(dict(subject=subject,sequence=seq,metrics=values))
 keys=('f1','brier','log_loss')
 paired={name:{k:ci([r['metrics']['fitted'][k]-r['metrics'][name][k] for r in rows]) for k in keys}
  for name in ('original','q05','oracle')}
 levels={name:{k:ci([r['metrics'][name][k] for r in rows]) for k in keys} for name in predictions}
 gate=all(paired[name]['brier']['ci95'][1]<0 and paired[name]['log_loss']['ci95'][1]<0 and
  paired[name]['f1']['ci95'][0]>=-.02 for name in ('original','q05'))
 out=dict(split=split,sequences=len(rows),levels=levels,paired=paired,gate_pass=gate,
  scope='Sensor-domain ground offset from motion only; oracle uses loading labels and is diagnostic. No physical tolerances changed.')
 dump(STORE/f'contact_ground_calibration_{split}_cases.json',rows)
 dump(HERE/f'results/contact_ground_calibration_{split}.json',out);print(json.dumps(out),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','fit','development','confirmation'])
 p.add_argument('--split',default='train',choices=['train','development','confirmation']);v=p.parse_args()
 if v.stage=='extract':extract(v.split)
 elif v.stage=='fit':fit()
 else:evaluate(v.stage)
