"""Reuse the corrected per-foot evaluator on the shared prescribed-contact panel."""
import csv,importlib.util,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
PRES=ROOT/'research/prescribed-contact-execution'
sys.path.insert(0,str(PRES))
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('prescribed_summary',PRES/'summarize_prescribed_contact.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
BASE=Path('/disk2/janine/mardm_prescribed_contact_physics_comparison/raw/step_2000/arm_P')
FINAL=Path('/disk2/janine/mardm_five_objective_continuation/generation/step_2100')
OUT=ROOT/'research/five-objective-gradient-correction/results/continuation'
SEEDS=tuple(range(2026122901,2026122909))

def write(path,rows):
 names=list(dict.fromkeys(k for r in rows for k in r))
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=names);w.writeheader();w.writerows(rows)
def main():
 allrows=[]; allevents=[]; identities=[]
 for arm in ('Init','A','C','D'):
  step=2000 if arm=='Init' else 2100
  for plan in ev.PLANS:
   for seed in SEEDS:
    path=BASE/plan/f'seed_{seed}.npz' if arm=='Init' else FINAL/f'arm_{arm}'/plan/f'seed_{seed}.npz'
    with np.load(path,allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
    if arrays['states'].shape != np.asarray(ev.PLANS[plan]['states']).shape or not np.array_equal(arrays['states'],np.asarray(ev.PLANS[plan]['states'])):
     raise RuntimeError(f'prescribed plan mismatch: {path}')
    rows,conf,events,ids=ev.evaluate_motion(arm,step,plan,seed,arrays)
    allrows.extend(rows)
    allevents.extend(events)
    identities.append({'arm':arm,'step':step,'plan':plan,'seed':seed,'file':str(path)})
 write(OUT/'prescribed_generation_per_motion.csv',allrows)
 write(OUT/'prescribed_generation_events.csv',allevents)
 nums=[]
 for row in allrows:
  for k,v in row.items():
   if k in ('arm','step','plan','family','seed','foot','readout','level','scope','class_support','precision','recall','f1','confusion') or v is None:continue
   try: f=float(v)
   except (TypeError,ValueError):continue
   if np.isfinite(f):nums.append((row,k,f))
 groups=defaultdict(list)
 for row,k,v in nums:
  groups[(row['arm'],row['step'],row['family'],row['readout'],row['level'],row['scope'],row['foot'],k)].append(v)
 summary=[]
 for key,v in groups.items():summary.append(dict(zip(('arm','step','family','readout','level','scope','foot','metric'),key),rows=len(v),mean=float(np.mean(v)),median=float(np.median(v))))
 write(OUT/'prescribed_generation_summary.csv',summary)
 seed_groups=defaultdict(list)
 for row,k,v in nums:
  seed_groups[(row['arm'],row['family'],row['readout'],row['level'],row['scope'],row['foot'],k,int(row['seed']))].append(v)
 seedmean={k:float(np.mean(v)) for k,v in seed_groups.items()}
 paired=[]
 dims={(fam,read,lev,scope,foot,metric) for arm,fam,read,lev,scope,foot,metric,seed in seedmean}
 rng=np.random.default_rng(20261231)
 for fam,read,lev,scope,foot,metric in dims:
  for arm,ref in (('A','Init'),('C','Init'),('D','Init'),('C','A'),('D','A')):
   b={s:seedmean[(ref,fam,read,lev,scope,foot,metric,s)] for s in SEEDS if (ref,fam,read,lev,scope,foot,metric,s) in seedmean}
   a={s:seedmean[(arm,fam,read,lev,scope,foot,metric,s)] for s in b if (arm,fam,read,lev,scope,foot,metric,s) in seedmean}
   ids=sorted(set(a)&set(b))
   if not ids:continue
   diff=np.asarray([a[s]-b[s] for s in ids]);sim=diff[rng.integers(0,len(diff),size=(20000,len(diff)))].mean(1) if len(diff)>1 else np.asarray([diff[0]])
   paired.append({'comparison':f'{arm}-{ref}','family':fam,'readout':read,'level':lev,'scope':scope,'foot':foot,'metric':metric,'paired_seeds':len(ids),'reference_mean':float(np.mean([b[s] for s in ids])),'arm_mean':float(np.mean([a[s] for s in ids])),'difference':float(diff.mean()),'ci_low':float(np.quantile(sim,.025)),'ci_high':float(np.quantile(sim,.975))})
 write(OUT/'prescribed_generation_paired.csv',paired)
 write(OUT/'prescribed_generation_identity.csv',identities)
 print(f'validated {len(identities)} motions; wrote {len(allrows)} per-foot evaluator rows, {len(paired)} paired metrics')
if __name__=='__main__':main()
