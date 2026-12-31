"""Summarize matched continuation outputs with source-clustered paired intervals."""
import csv, json, hashlib, os
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
SERVER=Path(os.environ.get('PHYS_CONTINUATION_SERVER','/disk2/janine/mardm_five_objective_continuation'))
OUT=Path(os.environ.get('PHYS_CONTINUATION_OUT',str(ROOT/'research/five-objective-gradient-correction/results/continuation')))
UPDATES=(2000,2001,2005,2010,2025,2050,2100)
ARMS=('A','C','D')

def readcsv(path):
 with open(path,newline='') as f: return list(csv.DictReader(f))
def key(r): return (int(r['source_id']),int(r['replica']),int(r['foot_index']),int(r['state']),int(r['edge']))
def boot(v,seed):
 v=np.asarray(v,dtype=float); rng=np.random.default_rng(seed)
 if len(v)<2: return (float('nan'),float('nan'))
 idx=rng.integers(0,len(v),size=(4000,len(v)))
 x=v[idx].mean(axis=1)
 return tuple(map(float,np.quantile(x,[.025,.975])))
def save(path,rows):
 if not rows:return
 names=list(dict.fromkeys(k for r in rows for k in r))
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=names);w.writeheader();w.writerows(rows)
def loadbase(name): return {key(r):r for r in readcsv(SERVER/f'common_baseline_{name}_edges.csv')}
def summary_rows(base,cur,arm,update,split):
 by=defaultdict(list)
 for r in cur:
  b=base.get(key(r))
  if b is None:continue
  fam=b['family']; cat=b['fixed_baseline_category']; foot=r['foot']
  cats=[cat]
  if cat in ('overpredicted','underpredicted','within_tolerance','near_stationary'): cats.append('both')
  elif fam=='STICK': cats=['STICK','both']
  for f in (foot,'both'):
   for c in cats: by[fam,c,f].append((int(r['source_id']),float(b['absolute_error_m_s']),float(r['absolute_error_m_s']),float(b['predicted_speed_m_s']),float(r['predicted_speed_m_s']),float(r['reference_speed_m_s'])))
 out=[]; source_out=[]
 for (fam,cat,foot),vals in sorted(by.items()):
  per=defaultdict(list)
  for src,e0,e1,p0,p1,ref in vals:per[src].append((e0,e1,p0,p1,ref))
  srcdiff=np.array([100*(np.mean([x[1] for x in vv])-np.mean([x[0] for x in vv])) for vv in per.values()])
  for src,vv in per.items():
   source_out.append({'split':split,'arm':arm,'global_update':update,'family':fam,'baseline_category':cat,'foot':foot,'source_id':src,'edges':len(vv),
    'initial_mae_cm_s':100*np.mean([x[0] for x in vv]),'current_mae_cm_s':100*np.mean([x[1] for x in vv]),
    'mae_change_cm_s':100*(np.mean([x[1] for x in vv])-np.mean([x[0] for x in vv]))})
  corr=[]
  for _,_,_,p0,p1,ref in vals:
   if cat=='overpredicted':corr.append(p1<p0)
   elif cat=='underpredicted':corr.append(p1>p0)
   elif cat=='STICK':corr.append(p1<p0)
   else:corr.append(np.nan)
  ci=boot(srcdiff,20261231+update+ord(arm)+len(fam)+len(cat)+(0 if foot=='both' else 1))
  out.append({'split':split,'arm':arm,'global_update':update,'family':fam,'baseline_category':cat,'foot':foot,
   'edges':len(vals),'sources':len(per),'initial_edge_mae_cm_s':100*np.mean([x[1] for x in vals]),
   'current_edge_mae_cm_s':100*np.mean([x[2] for x in vals]),'edge_mae_change_cm_s':100*np.mean([x[2]-x[1] for x in vals]),
   'source_balanced_mae_change_cm_s':float(srcdiff.mean()),'source_bootstrap_ci_low_cm_s':ci[0],'source_bootstrap_ci_high_cm_s':ci[1],
   'fraction_source_mae_reduced':float(np.mean(srcdiff<0)),'fraction_edges_speed_moved_toward_reference':float(np.nanmean(corr)) if np.isfinite(corr).any() else None,
   'fraction_overshot_reference':float(np.mean([(p1-ref)*(1 if cat=='overpredicted' else -1)<0 for _,_,_,p0,p1,ref in vals])) if cat in ('overpredicted','underpredicted') else None})
 return out,source_out
def main():
 all_validation=[]; all_source=[]; all_motion=[]; dynamic=[]; five=[]; five_src=[]
 common=json.load(open(SERVER/'common_baseline.json'))
 for split,basekey in (('fixed','fixed'),('unseen','unseen')):
  base=loadbase(basekey)
  wanted=UPDATES if split=='fixed' else (2000,2100)
  for arm in ARMS:
   for u in wanted:
    nm=f'validation_{u}' if split=='fixed' else f'validation_unseen_{u}'
    p=SERVER/arm/f'{nm}_edges.csv'; js=SERVER/arm/f'{nm}.json'
    if u==2000:
     d=common[split]['summary'];rr=list(base.values())
    else:
     if not p.exists():continue
     rr=readcsv(p);d=json.load(open(js))
    sm,src=summary_rows(base,rr,arm,u,split);all_validation.extend(sm);all_source.extend(src)
    og=defaultdict(list)
    for r in rr:
     b=base.get(key(r))
     if b is None:continue
     fam,cat=b['family'],b['fixed_baseline_category']
     if fam=='STICK': obj='STICK_speed'; val=float(r['predicted_speed_m_s']); initial=float(b['predicted_speed_m_s'])
     elif fam=='AIR' and cat=='overpredicted':obj='AIR_over';val=float(r['absolute_error_m_s']);initial=float(b['absolute_error_m_s'])
     elif fam=='AIR' and cat=='underpredicted':obj='AIR_under';val=float(r['absolute_error_m_s']);initial=float(b['absolute_error_m_s'])
     elif fam=='SLIDE' and cat=='overpredicted':obj='SLIDE_over';val=float(r['absolute_error_m_s']);initial=float(b['absolute_error_m_s'])
     elif fam=='SLIDE' and cat=='underpredicted':obj='SLIDE_under';val=float(r['absolute_error_m_s']);initial=float(b['absolute_error_m_s'])
     else:continue
     for ft in (r['foot'],'both'):
      og[obj,ft].append((int(r['source_id']),initial,val))
    for (obj,ft),vals in og.items():
     per0=defaultdict(list);per1=defaultdict(list)
     for src,x,y in vals:per0[src].append(x);per1[src].append(y)
     ds=np.asarray([100*(np.mean(per1[s])-np.mean(per0[s])) for s in per0])
     ci=boot(ds,2031000+u+ord(arm)+len(obj)+(0 if ft=='both' else 1))
     five.append({'split':split,'arm':arm,'global_update':u,'objective':obj,'foot':ft,'edges':len(vals),'sources':len(per0),
       'initial_edge_objective_cm_s':float(100*np.mean([v[1] for v in vals])),'current_edge_objective_cm_s':float(100*np.mean([v[2] for v in vals])),
       'edge_change_cm_s':float(100*np.mean([v[2]-v[1] for v in vals])),'source_balanced_change_cm_s':float(ds.mean()),'source_ci_low_cm_s':ci[0],'source_ci_high_cm_s':ci[1]})
     for s in per0:five_src.append({'split':split,'arm':arm,'global_update':u,'objective':obj,'foot':ft,'source_id':s,'initial_mean':float(np.mean(per0[s])),'current_mean':float(np.mean(per1[s])),'change_cm_s':float(100*(np.mean(per1[s])-np.mean(per0[s])))})
    for k,v in d['motion_metrics'].items():
     if isinstance(v,(int,float)) and v is not None:all_motion.append({'split':split,'arm':arm,'global_update':u,'metric':k,'value':v})
    for group,metrics in d['objective_values'].items():dynamic.append({'split':split,'arm':arm,'global_update':u,'metric':'dynamic_'+group,'value':metrics})
    for group,v in [('reconstruction',d['reconstruction']),('c2',d['c2']),('total',d['total'])]:dynamic.append({'split':split,'arm':arm,'global_update':u,'metric':group,'value':v})
    for group,v in d['physical'].items():dynamic.append({'split':split,'arm':arm,'global_update':u,'metric':'physical_'+group,'value':v})
 save(OUT/'validation_source_balanced_trajectory.csv',all_validation)
 save(OUT/'validation_per_source.csv',all_source)
 save(OUT/'validation_motion_metrics.csv',all_motion)
 save(OUT/'validation_objectives_dynamic.csv',dynamic)
 save(OUT/'validation_five_objectives_fixed_cohort.csv',five)
 save(OUT/'validation_five_objectives_per_source.csv',five_src)
 # Same-source arm contrasts for fixed baseline-defined cohorts.
 lookup={(r['split'],int(r['global_update']),r['arm'],r['family'],r['baseline_category'],r['foot']):r for r in all_validation}
 sl={(r['split'],int(r['global_update']),r['arm'],r['family'],r['baseline_category'],r['foot'],int(r['source_id'])):float(r['mae_change_cm_s']) for r in all_source}
 contrasts=[]
 for row in all_validation:
  if row['arm'] not in ('C','D'):continue
  key0=(row['split'],int(row['global_update']),'A',row['family'],row['baseline_category'],row['foot'])
  a=lookup.get(key0)
  if not a:continue
  k=(row['split'],int(row['global_update']),row['arm'],row['family'],row['baseline_category'],row['foot'])
  ka=(row['split'],int(row['global_update']),'A',row['family'],row['baseline_category'],row['foot'])
  ids=sorted(s for ss,u,aa,f,c,ft,s in sl if (ss,u,aa,f,c,ft)==k and (ss,u,'A',f,c,ft,s) in sl)
  paired=np.asarray([sl[k+(s,)]-sl[ka+(s,)] for s in ids])
  ci=boot(paired,20262000+int(row['global_update'])+ord(row['arm'])+len(row['family'])+len(row['baseline_category']))
  contrasts.append({'split':row['split'],'candidate_vs':'A','arm':row['arm'],'global_update':row['global_update'],'family':row['family'],'baseline_category':row['baseline_category'],'foot':row['foot'],
    'candidate_minus_A_edge_mae_change_cm_s':float(row['edge_mae_change_cm_s'])-float(a['edge_mae_change_cm_s']),
    'candidate_minus_A_source_balanced_change_cm_s':float(np.mean(paired)) if len(paired) else None,
    'paired_source_ci_low_cm_s':ci[0],'paired_source_ci_high_cm_s':ci[1],'paired_sources':len(ids),
    'n_candidate_sources':row['sources'],'n_A_sources':a['sources']})
 save(OUT/'validation_arm_contrasts.csv',contrasts)
 # Audit every matched stochastic training draw across arms.
 logs_available=all((SERVER/a/'training.jsonl').exists() for a in ARMS)
 stream=[]
 if logs_available:
  logs={a:[json.loads(x) for x in (SERVER/a/'training.jsonl').read_text().splitlines() if x] for a in ARMS}
  fields=('source_indices_sha256','batch_sha256','states_sha256','geometry_sha256','timesteps_sha256','forward_rng_before','forward_rng_after')
  for i in range(100):
   rec={'continuation_update':i+1}
   for f in fields:rec[f]=logs['A'][i].get(f)
   rec['all_arms_match']=all(all(logs[a][i].get(f)==rec[f] for f in fields) for a in ('C','D'))
   rec['all_fallbacks_false']=all(not logs[a][i].get('fallback') for a in ARMS)
   stream.append(rec)
  save(OUT/'matched_training_stream.csv',stream)
 print(json.dumps({'fixed_or_unseen_cohort_rows':len(all_validation),'motion_metric_rows':len(all_motion),'objective_rows':len(dynamic),'all_100_training_draws_match':all(r['all_arms_match'] for r in stream) if logs_available else None,'all_100_no_fallbacks':all(r['all_fallbacks_false'] for r in stream) if logs_available else None,'contrast_rows':len(contrasts)}))
if __name__=='__main__':main()
