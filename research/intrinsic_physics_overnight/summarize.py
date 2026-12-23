import csv,json,math
from pathlib import Path
import os
import numpy as np
ROOT=Path(os.environ.get('OVERNIGHT_RUNS','/disk2/janine/sogang_intrinsic_physics_overnight_20261224/runs_v4'))
ARMS=['control','c_0.0001','c_0.001','c_0.01']
BASE=Path('/home/sogang/jaehoon/MARDM/research/human-rewrite-gradient-conflict/results/REPORT.md')

def write(p,rows):
 if not rows:return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 metric_rows=[];paired=[];gradient=[];updates=set();trainlogs={};matching=[]
 for arm in ARMS:
  d=ROOT/arm
  for p in d.glob('metrics_*.json'):
   step=int(p.stem.split('_')[-1]);updates.add(step)
   panel=p.stem.split('_')[1]
   for r in json.loads(p.read_text()):metric_rows.append(dict(arm=arm,step=step,panel=panel,**r))
  for p in d.glob('grad_*.json'):
   step=int(p.stem.split('_')[-1]);updates.add(step)
   for r in json.loads(p.read_text()):gradient.append(dict(arm=arm,step=step,**r))
 write(ROOT/'per_prompt.csv',metric_rows);write(ROOT/'gradient_batches.csv',gradient)
 metrics=sorted({k for r in metric_rows for k,v in r.items() if isinstance(v,(int,float)) and not isinstance(v,bool)})
 for step in sorted(updates):
  for panel in ('historical8','expanded32'):
   byarm={a:{r['prompt']:r for r in metric_rows if r['arm']==a and r['step']==step and r['panel']==panel} for a in ARMS}
   if not byarm['control']:continue
   for arm in ARMS[1:]:
    common=sorted(set(byarm['control'])&set(byarm[arm]))
    for met in metrics:
     dif=[]
     for prompt in common:
      x,y=byarm[arm][prompt].get(met),byarm['control'][prompt].get(met)
      if isinstance(x,(int,float)) and isinstance(y,(int,float)) and math.isfinite(x) and math.isfinite(y):dif.append(x-y)
     if not dif:continue
     d=np.asarray(dif); rng=np.random.default_rng(3407+step+len(met));boot=np.mean(d[rng.integers(0,len(d),(10000,len(d)))],axis=1)
     paired.append(dict(step=step,panel=panel,arm=arm,metric=met,n=len(d),control_mean=float(np.mean([byarm['control'][p][met] for p in common if isinstance(byarm['control'][p].get(met),(int,float)) and math.isfinite(byarm['control'][p][met])])),arm_mean=float(np.mean([byarm[arm][p][met] for p in common if isinstance(byarm[arm][p].get(met),(int,float)) and math.isfinite(byarm[arm][p][met])])),paired_difference=float(d.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),percent_change=float(d.mean()/max(abs(np.mean([byarm['control'][p][met] for p in common if isinstance(byarm['control'][p].get(met),(int,float)) and math.isfinite(byarm['control'][p][met])])),1e-12)*100)))
 write(ROOT/'paired_prompt_differences.csv',paired)
 # compact learning and loss curves from each raw training log
 logs=[]
 for arm in ARMS:
  for line in (ROOT/arm/'training.jsonl').read_text().splitlines():
   x=json.loads(line);trainlogs.setdefault(x['step'],{})[arm]=x
   logs.append(dict(arm=arm,**{k:v for k,v in x.items() if k!='components'},**{'component_'+k:v for k,v in x['components'].items()}))
 write(ROOT/'training_metrics.csv',logs)
 for step,arms in sorted(trainlogs.items()):
  if len(arms)==4:
   fields=('data_sha256','indices_sha256','timestep_sha256')
   equal=all(len({arms[a][k] for a in ARMS})==1 for k in fields)
   matching.append(dict(step=step,all_four=True,matched=equal,**{k:arms[ARMS[0]][k] for k in fields}))
 for step in sorted(updates):
  for panel in ('historical8','expanded32'):
   paths=[ROOT/a/f'generated_{panel}_{step:04d}.npz' for a in ARMS]
   if all(p.exists() for p in paths):
    arr=[np.load(p) for p in paths]
    equal=all(np.array_equal(arr[0][k],q[k]) for q in arr[1:] for k in ('states','geometry','lengths'))
    matching.append(dict(step=step,panel=panel,matched=equal))
 (ROOT/'matching.json').write_text(json.dumps(matching,indent=2)+'\n')
 print('metrics',len(metric_rows),'gradient batches',len(gradient),'paired rows',len(paired),'completed eval updates',sorted(updates))
if __name__=='__main__':main()
