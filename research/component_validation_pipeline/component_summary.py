"""Descriptive source-level contact controls and teacher-forced contrasts."""
from common import *
from cv_stats import ci
from collections import defaultdict

def aggregate():
 d=json.loads((STORE/'components_64.json').read_text())['contact']
 diag=json.loads((STORE/'components_24.json').read_text())['contact']
 ids={r['id'] for r in diag}
 counts=sum((np.asarray(r['posterior']['transition_counts']) for r in diag),np.zeros((7,7)))+1
 logtrans=np.log(counts/counts.sum(1,keepdims=True))
 comparisons=[];categories=defaultdict(list)
 for r in d:
  post=r['posterior'];cm=np.asarray(post['transition_counts']);den=cm.sum()+2
  baseline=float(((cm*logtrans).sum()-2*np.log(7))/den)
  if r['id'] not in ids:comparisons.append(r['prior_logp']-baseline)
  z={}
  for k in ('switches_per_s','both_air','both_ground','left_only','right_only'):
   z[k]=(post[k],float(np.mean([p[k] for p in r['prior']])))
  z['occupancy_l1']=float(np.abs(np.asarray(post['occupancy'])-np.mean([p['occupancy'] for p in r['prior']],0)).sum())
  dur=lambda p:np.mean([v for vs in p['durations'].values() for v in vs])
  z['episode_frames']=(float(dur(post)),float(np.mean([dur(p) for p in r['prior']])))
  categories[r['category']].append(z)
 out={'prior_minus_stationary_transition_logp_per_frame':ci(comparisons),
      'baseline':'Add-one stationary transition frequencies from 24 diagnostic sources, uniform initial; evaluation excludes those sources. Prior score conditioned on a posterior draw, so this is descriptive.',
      'categories':{}}
 for cat,rs in categories.items():
  out['categories'][cat]={}
  for k in rs[0]:
   if k=='occupancy_l1':out['categories'][cat][k]=ci([r[k] for r in rs])
   else:out['categories'][cat][k]=dict(posterior=ci([r[k][0] for r in rs]),prior=ci([r[k][1] for r in rs]),
      prior_minus_posterior=ci([r[k][1]-r[k][0] for r in rs]))
 dump(HERE/'results'/'contact_prior_summary.json',out)
 teachers={}
 for model in ('P0','J3'):
  rows=json.loads((STORE/f'teacher_{model}.json').read_text())
  for t in (0,10,25,40,49):
   for mask in (.5,1.):
    block=[r for r in rows if r['t']==t and r['mask']==mask]
    for condition in ('correct','shifted','shuffled','absent'):
     subset=[r for r in block if r['condition']==condition]
     good={r['source']:r for r in block if r['condition']=='correct'}
     teachers[f'{model}_t{t}_mask{mask}_{condition}']=dict(mse=ci([r['mse'] for r in subset]),
      minus_correct=ci([r['mse']-good[r['source']]['mse'] for r in subset]),
      endpoint_nll=ci([r['endpoint_nll'] for r in subset]),reverse_kl=ci([r['reverse_kl'] for r in subset]),
      changed_mse=ci([r['changed_mse'] for r in subset]),unchanged_mse=ci([r['unchanged_mse'] for r in subset]))
 dump(HERE/'results'/'teacher_summary.json',teachers)
 for n in (24,64):
  dump(HERE/'results'/f'components_summary_{n}.json',json.loads((STORE/f'components_summary_{n}.json').read_text()))
 for f in ('fixtures.json','fixtures_refined.json'):
  d=json.loads((STORE/f).read_text())
  p=[]
  for row in d['prior']:
   draws=row['draws'];p.append(dict(prompt=row['prompt'],
    occupancy=np.mean([v['occupancy'] for v in draws],0).tolist(),
    switches_per_s=float(np.mean([v['switches_per_s'] for v in draws])),
    left_only=float(np.mean([v['left_only'] for v in draws])),
    right_only=float(np.mean([v['right_only'] for v in draws]))))
  dump(HERE/'results'/f,d|{'prior':p})
if __name__=='__main__':aggregate()
