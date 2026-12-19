"""Source-clustered residual distributions, paired effects and reference-curve figures."""
import csv,gzip,sys,glob,math,re
from collections import defaultdict
from common import *
from cv_stats import ci
from physical import NAMES
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SPEED={10,11,12}
def dist(v,code):
 return stats.rayleigh(scale=1/math.sqrt((4-math.pi)/2)) if False else None
def describe(a,code):
 # Columns source, residual, episode, value, target mean, target SD
 v=a[:,3].astype(float);mu=a[:,4].astype(float);sd=a[:,5].astype(float)
 z=(v-mu)/sd
 if code in SPEED:
  scale=sd/math.sqrt((4-math.pi)/2);u=stats.rayleigh.cdf(v,scale=scale)
  nll=-stats.rayleigh.logpdf(np.maximum(v,1e-12),scale=scale)
 else:
  u=stats.norm.cdf(z);nll=-stats.norm.logpdf(v,loc=mu,scale=sd)
 cover=(u>=.025)&(u<=.975);tail=(u<.0013499)|(u>.9986501)
 ids=np.unique(a[:,0]).astype(int)
 per=[]
 for i in ids:
  q=a[:,0]==i
  per.append(dict(source=int(i),mean=float(v[q].mean()),variance=float(v[q].var()),
   zmean=float(z[q].mean()),zsecond=float((z[q]**2).mean()),coverage=float(cover[q].mean()),
   tail=float(tail[q].mean()),nll=float(nll[q].mean()),count=int(q.sum())))
 # Episode keys include source, since episode IDs are local.
 keys=np.stack([a[:,0],a[:,2]],1);_,inv=np.unique(keys,axis=0,return_inverse=True)
 count=np.bincount(inv);avg=np.bincount(inv,weights=v)/count
 within=float(np.mean((v-avg[inv])**2));between=float(np.mean((avg[inv]-v.mean())**2))
 summary=dict(observations=len(v),sources=len(ids),episodes=len(count),target_mean=float(mu.mean()),
  target_sd=float(sd.mean()),target_variance_mean=float((sd**2).mean()),
  target_variance_pooled=float((sd**2).mean()+mu.var()),mean=float(v.mean()),variance=float(v.var()),
  pooled_nll=float(nll.mean()),standardized_mean=float(z.mean()),
  standardized_sd=float(z.std()),quantiles=np.quantile(v,[.01,.025,.1,.5,.9,.975,.99]).tolist(),
  source_mean=ci([r['mean'] for r in per]),source_zmean=ci([r['zmean'] for r in per]),
  coverage=ci([r['coverage'] for r in per]),tail=ci([r['tail'] for r in per]),
  nll=ci([r['nll'] for r in per]),within_episode_variance=within,between_episode_variance=between)
 return summary,per
def read_levels():
 levels={}
 for name in ('recorded_24','ae_24','recorded_64','ae_64'):
  levels[name]=np.load(STORE/f'{name}.npz')['observations']
 for model in ('P0','J3'):
  proxies=sorted(STORE.glob(f'proxy_{model}_d*_*.npz'))
  if proxies:levels[f'production_proxy_{model}']=np.concatenate([np.load(f)['observations'] for f in proxies])
  for t in (0,10,25,40,49):
   files=sorted(STORE.glob(f'teacher_{model}_t{t}_*.npz'))
   if files:levels[f'teacher_{model}_t{t}']=np.concatenate([np.load(f)['observations'] for f in files])
 for folder in sorted(STORE.glob('gen_*')):
  if not (folder/'complete.json').exists():continue
  files=sorted(folder.glob('batch_*.npz'))
  if not files:continue
  if folder.name.endswith('_trace'):
   zs=[dict(np.load(f)) for f in files]
   levels[folder.name+'_final']=np.concatenate([z['observations'] for z in zs])
   for k,name in enumerate(zs[0]['trace_names']):
    levels[folder.name+'_'+str(name)]=np.concatenate([z[f'trace_{k}'] for z in zs])
  else:levels[folder.name]=np.concatenate([np.load(f)['observations'] for f in files])
 # Match the trace panel exactly across all five stages.
 trace='gen_24_P0_correct_cfg1_d0_trace'
 if trace+'_mar8_t25_xstart' in levels:
  ids=np.unique(levels[trace+'_mar8_t25_xstart'][:,0])
  for name in ('recorded_24','ae_24','teacher_P0_t25','gen_24_P0_correct_cfg1_d0'):
   if name in levels:levels[name+'_tracepanel']=levels[name][np.isin(levels[name][:,0],ids)]
 return levels
def figures(levels):
 out=HERE/'figures';out.mkdir(exist_ok=True)
 for model in ('P0','J3'):
  trace=f'gen_24_{model}_correct_cfg1_d0_trace'
  if trace+'_mar8_t25_xstart' not in levels:continue
  ids=np.unique(levels[trace+'_mar8_t25_xstart'][:,0])
  bases=['recorded_24','ae_24',f'teacher_{model}_t25']
  names=[]
  for base in bases:
   name=base+'_'+model+'_matched'
   levels[name]=levels[base][np.isin(levels[base][:,0],ids)];names.append(name)
  names += [trace+'_mar8_t25_xstart',trace+'_final']
  for code,label in enumerate(NAMES):
   fig,axes=plt.subplots(3,len(names),figsize=(3.15*len(names),8),squeeze=False)
   for col,name in enumerate(names):
    a=levels[name];a=a[a[:,1]==code]
    if not len(a):continue
    z=(a[:,3]-a[:,4])/a[:,5];z=np.sort(z)
    if len(z)>10000:z=z[np.linspace(0,len(z)-1,10000).astype(int)]
    if code in SPEED:
     scale=1/math.sqrt((4-math.pi)/2)
     ref=stats.rayleigh(loc=-math.sqrt(math.pi/2)*scale,scale=scale)
    else:ref=stats.norm()
    lo,hi=np.quantile(z,[.005,.995]);lo=min(lo,ref.ppf(.005));hi=max(hi,ref.ppf(.995))
    xx=np.linspace(lo,hi,300)
    axes[0,col].hist(z,bins=50,range=(lo,hi),density=True,alpha=.55)
    axes[0,col].plot(xx,ref.pdf(xx),'r');axes[0,col].set_title(name.replace('gen_24_','').replace('_','\n'),fontsize=8)
    p=(np.arange(len(z))+.5)/len(z)
    axes[1,col].plot(ref.ppf(p),z,'.',ms=1);axes[1,col].plot(xx,xx,'r',lw=1)
    axes[2,col].plot(z,p,label='empirical');axes[2,col].plot(xx,ref.cdf(xx),'r',label='reference')
   for i,title in enumerate(('Density','Q–Q','ECDF')):axes[i,0].set_ylabel(title)
   fig.suptitle(model+' · '+label+' · standardized by virtual target');fig.tight_layout()
   fig.savefig(out/f'{model}_{label}.png',dpi=105);plt.close(fig)
def motion_effects():
 out={}
 ref=STORE/'reference_metrics.json'
 if ref.exists():
  out.update(json.loads(ref.read_text()))
  for name in ('recorded_24','ae_24'):
   movement=json.loads((STORE/(name+'_movement.json')).read_text())
   for r,extra in zip(out[name],movement):r.update(extra)
 for folder in sorted(STORE.glob('gen_*')):
  if not (folder/'complete.json').exists() or folder.name.endswith('_trace'):continue
  rows=[]
  for file in sorted(folder.glob('batch_*.npz')):
   a=dict(np.load(file));base=json.loads(str(a['movement']))
   for i,r in zip(a['indices'],base):rows.append(dict(source=int(i),**r))
  off=folder/'offline_version2.json'
  if not off.exists():off=folder/'offline.json'
  if off.exists():
   other={r['source']:r for r in json.loads(off.read_text())}
   for r in rows:r.update({k:v for k,v in other[r['source']].items() if k not in ('source','inferred_path')})
  out[folder.name]=rows
 return out
def paired(rows):
 # Average repeated draws within source before bootstrapping.
 groups=defaultdict(lambda:defaultdict(list))
 for name,rr in rows.items():
  group=re.sub(r'_d[01]$','',name)
  for r in rr:groups[group][r['source']].append(r)
 rows={}
 for name,byid in groups.items():
  rows[name]=[]
  for i,rs in byid.items():
   keys=set().union(*(r.keys() for r in rs))-{'source'}
   out={'source':i}
   for k in keys:
    vals=[r[k] for r in rs if isinstance(r.get(k),(int,float))]
    out[k]=float(np.mean(vals)) if vals else None
   rows[name].append(out)
 summary={};effects={}
 for name,rr in rows.items():
  keys=set().union(*(r.keys() for r in rr))-{'source'}
  summary[name]={k:ci([r.get(k) for r in rr]) for k in keys}
 for name,rr in rows.items():
  for comp in [name.replace('_P0_','_J3_') if '_P0_' in name else '',name.replace('cfg1','cfg4.5') if 'cfg1' in name else '',
               name.replace('_correct_','_shifted_') if '_correct_' in name else '',
               name.replace('_correct_','_manual_') if '_correct_' in name else '',
               name.replace('_correct_','_prior_') if '_correct_' in name else '']:
   if not comp or comp==name or comp not in rows:continue
   a={r['source']:r for r in rr};b={r['source']:r for r in rows[comp]}
   keys=set.intersection(*(set(r) for r in rr))&set.intersection(*(set(r) for r in rows[comp]))-{'source'}
   effects[comp+' minus '+name]={k:ci([b[i][k]-a[i][k] for i in a.keys()&b.keys()
    if isinstance(a[i][k],(int,float)) and isinstance(b[i][k],(int,float))]) for k in keys}
 for a,b in [('ae_24','recorded_24'),('gen_24_P0_correct_cfg1','ae_24'),('gen_24_J3_correct_cfg1','ae_24')]:
  if a not in rows or b not in rows:continue
  aa={r['source']:r for r in rows[a]};bb={r['source']:r for r in rows[b]}
  keys=set.intersection(*(set(r) for r in rows[a]))&set.intersection(*(set(r) for r in rows[b]))-{'source'}
  effects[a+' minus '+b]={k:ci([aa[i][k]-bb[i][k] for i in aa.keys()&bb.keys()
    if isinstance(aa[i][k],(int,float)) and isinstance(bb[i][k],(int,float))]) for k in keys}
 return summary,effects
def main():
 levels=read_levels();summary={};categories={};perpath=STORE/'residual_per_source.csv.gz'
 with gzip.open(perpath,'wt',newline='') as f:
  w=csv.writer(f);w.writerow(['level','residual','source','mean','variance','zmean','zsecond','coverage','tail','nll','count'])
  for level,a in levels.items():
   summary[level]={};categories[level]={}
   for code,label in enumerate(NAMES):
    sub=a[a[:,1]==code]
    if not len(sub):continue
    s,per=describe(sub,code);summary[level][label]=s
    bycat=defaultdict(list);pr=panel(64 if '_64' in level else 24)
    for r in per:bycat[pr[r['source']]['category']].append(r)
    categories[level][label]={cat:{k:ci([r[k] for r in rr]) for k in ('mean','zmean','coverage','tail','nll')} for cat,rr in bycat.items()}
    for r in per:w.writerow([level,label,*[r[k] for k in ('source','mean','variance','zmean','zsecond','coverage','tail','nll','count')]])
 dump(HERE/'results'/'physical_distributions.json',summary)
 with gzip.open(HERE/'results'/'physical_by_category.json.gz','wt') as f:json.dump(categories,f,allow_nan=False)
 rows=motion_effects();s,e=paired(rows)
 diversity={}
 for folder in sorted(STORE.glob('gen_*_d0')):
  other=folder.with_name(folder.name[:-1]+'1')
  if not (folder/'complete.json').exists() or not (other/'complete.json').exists():continue
  n=int(folder.name.split('_')[1]);z=np.load(STORE/f'plans_{n}.npz');ls=z['lengths']
  from models.foot_contact.inference import recover_world_joints
  vals=[]
  for f in sorted(folder.glob('batch_*.npz')):
   a=dict(np.load(f));b=dict(np.load(other/f.name));ix=a['indices']
   l=torch.tensor(ls[ix]);mu=torch.tensor(z['mean']);sd=torch.tensor(z['std'])
   ja=recover_world_joints(torch.tensor(a['motion']),l,mu,sd)
   jb=recover_world_joints(torch.tensor(b['motion']),l,mu,sd)
   # Horizontal root centering separates pose diversity from global travel.
   ja[...,0]-=ja[:,:,0:1,0].clone();ja[...,2]-=ja[:,:,0:1,2].clone()
   jb[...,0]-=jb[:,:,0:1,0].clone();jb[...,2]-=jb[:,:,0:1,2].clone()
   for k,i in enumerate(ix):vals.append(float((ja[k,:ls[i]]-jb[k,:ls[i]]).square().sum(-1).mean().sqrt()))
  diversity[folder.name[:-3]]=ci(vals)
 dump(HERE/'results'/'motion_diversity.json',diversity)
 # The diagnostic panel is nested in confirmation. Report disjoint sources separately.
 diag={r['source_id'] for r in panel(24)}
 held={k:[r for r in v if panel(64)[r['source']]['source_id'] not in diag] for k,v in rows.items() if k.startswith('gen_64_')}
 if held:
  hs,he=paired(held);dump(HERE/'results'/'confirmation_new40.json',dict(summary=hs,effects=he))
 motioncats={}
 for name,rr in rows.items():
  if not name.startswith('gen_'):continue
  n=int(name.split('_')[1]);pr=panel(n);by=defaultdict(list)
  for r in rr:by[pr[r['source']]['category']].append(r)
  motioncats[name]={cat:{k:ci([r.get(k) for r in rs if isinstance(r.get(k),(int,float))])
    for k in set().union(*(r.keys() for r in rs))-{'source'}} for cat,rs in by.items()}
 with gzip.open(HERE/'results'/'motion_by_category.json.gz','wt') as f:json.dump(motioncats,f,allow_nan=False)
 dump(HERE/'results'/'motion_summary.json',s);dump(HERE/'results'/'paired_effects.json',e)
 with gzip.open(HERE/'results'/'per_motion.json.gz','wt') as f:json.dump(rows,f,allow_nan=False)
 figures(levels)
 dump(STORE/'synthesis_complete.json',dict(levels=len(levels),generation_settings=len(rows),per_source=str(perpath)))
 print('synthesis',len(levels),len(rows),flush=True)
if __name__=='__main__':main()
