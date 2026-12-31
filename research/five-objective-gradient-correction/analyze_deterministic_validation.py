"""Paired source-level contrasts and correction/degradation fractions."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'research/five-objective-gradient-correction/results/deterministic_validation'
SERVER=Path('/disk2/janine/mardm_five_objective_continuation/deterministic_validation')
UPDATES=(2000,2001,2005,2010,2025,2050,2100)

def read(path):return list(csv.DictReader(path.open()))
def write(path,rows):
 if not rows:return
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def boot(x,seed):
 x=np.asarray(x,dtype=float);rng=np.random.default_rng(seed)
 if len(x)<2:return (float('nan'),float('nan'))
 y=x[rng.integers(0,len(x),size=(5000,len(x)))].mean(1)
 return tuple(map(float,np.quantile(y,[.025,.975])))

def main():
 src=read(DATA/'validation_per_source.csv'); lookup=defaultdict(dict)
 for r in src:
  if r['foot']!='both':continue
  lookup[(r['split'],int(r['global_update']),r['arm'],r['family'],r['baseline_category'])][int(r['source_id'])]=float(r['current_mae_cm_s'])
 pair=[]
 for split in ('fixed','unseen'):
  ups=UPDATES if split=='fixed' else (2000,2100)
  for update in ups:
   groups=sorted({(f,c) for s,u,a,f,c in lookup if s==split and u==update})
   for fam,cat in groups:
    for a,b in [('A','BASE'),('C','BASE'),('D','BASE'),('C','A'),('D','A'),('D','C')]:
     aval=lookup.get((split,update,a,fam,cat),{})
     if b=='BASE':
      initial=lookup.get((split,2000,'A',fam,cat),{})
      ids=sorted(set(aval)&set(initial)); diffs=[aval[i]-initial[i] for i in ids]
      refvals=[initial[i] for i in ids];candvals=[aval[i] for i in ids]
     else:
      bval=lookup.get((split,update,b,fam,cat),{})
      ids=sorted(set(aval)&set(bval));diffs=[aval[i]-bval[i] for i in ids]
      refvals=[bval[i] for i in ids];candvals=[aval[i] for i in ids]
     if not ids:continue
     lo,hi=boot(diffs,3100000+update+sum(map(ord,a))+sum(map(ord,b))+len(fam)+len(cat))
     pair.append({'split':split,'global_update':update,'family':fam,'baseline_category':cat,'contrast':f'{a}-{b}','paired_sources':len(ids),
       'reference_source_balanced_mae_cm_s':float(np.mean(refvals)),'candidate_source_balanced_mae_cm_s':float(np.mean(candvals)),
       'difference_cm_s':float(np.mean(diffs)),'ci_low_cm_s':lo,'ci_high_cm_s':hi})
 write(DATA/'validation_pairwise_source_contrasts.csv',pair)
 # Edge-level repair and degradation, with source means as resampling units.
 forsplit={}
 for split in ('fixed','unseen'):
  base_rows=read(SERVER/'BASE'/f'{split}_2000_edges.csv')
  basemap={(int(r['source_id']),int(r['replica']),int(r['foot_index']),int(r['state']),int(r['edge'])):r for r in base_rows}
  ups=UPDATES if split=='fixed' else (2000,2100)
  for arm in ('A','C','D'):
   for update in ups:
    p=SERVER/'BASE'/f'{split}_2000_edges.csv' if update==2000 else (SERVER/arm/(f'fixed_{update}_edges.csv' if split=='fixed' else 'unseen_2100_edges.csv'))
    cur=read(p)
    groups=defaultdict(lambda:defaultdict(list))
    for r in cur:
     k=(int(r['source_id']),int(r['replica']),int(r['foot_index']),int(r['state']),int(r['edge']))
     b=basemap.get(k)
     if b is None:continue
     fam=b['family'];cat=b['dynamic_category'];source=int(r['source_id'])
     if fam not in ('AIR','SLIDE'):continue
     e0=abs(float(b['signed_error_m_s']));e1=abs(float(r['signed_error_m_s']))
     direction=(cat=='overpredicted' and float(r['predicted_speed_m_s'])<float(b['predicted_speed_m_s'])) or (cat=='underpredicted' and float(r['predicted_speed_m_s'])>float(b['predicted_speed_m_s']))
     correct=cat in ('overpredicted','underpredicted') and e1<e0
     satisfactory=cat=='within_tolerance'
     degraded=satisfactory and e1>.05
     worsened=satisfactory and e1>e0+1e-8
     groups[(fam,cat)][source].append((correct,direction,degraded,worsened))
    for (fam,cat),sources in groups.items():
     vals=[]
     for source,items in sources.items():
      n=len(items); vals.append({'source':source,'edge_n':n,'edge_correct':np.mean([x[0] for x in items]),'edge_direction':np.mean([x[1] for x in items]),'edge_degraded':np.mean([x[2] for x in items]),'edge_worsened':np.mean([x[3] for x in items])})
     for metric in ('edge_correct','edge_direction','edge_degraded','edge_worsened'):
      ar=np.array([v[metric] for v in vals]);lo,hi=boot(ar,4100000+update+ord(arm)+len(fam)+len(cat)+len(metric))
      forsplit.setdefault((split,arm,update,fam,cat),{})[metric]=(float(ar.mean()),lo,hi,len(ar),sum(v['edge_n'] for v in vals))
 frac=[]
 for (split,arm,update,fam,cat),d in sorted(forsplit.items()):
  for k,label in [('edge_correct','initially incorrect edges with lower absolute error'),('edge_direction','initially incorrect edges moving toward reference'),('edge_degraded','initially within-tolerance edges now outside ±5 cm/s'),('edge_worsened','initially within-tolerance edges with increased error')]:
   if k not in d:continue
   mean,lo,hi,ns,ne=d[k]
   frac.append({'split':split,'arm':arm,'global_update':update,'family':fam,'baseline_category':cat,'measure':label,'source_balanced_fraction':mean,'ci_low':lo,'ci_high':hi,'sources':ns,'edges':ne})
 write(DATA/'validation_repair_degradation_fractions.csv',frac)
 print(f'{len(pair)} paired source contrasts, {len(frac)} correction/degradation summaries')
if __name__=='__main__':main()
