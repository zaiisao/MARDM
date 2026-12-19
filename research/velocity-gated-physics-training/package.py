"""Package complete server outputs into compact, inspectable repository tables."""
import csv,gzip,json,shutil
from pathlib import Path
from vg_common import OUT
HERE=Path(__file__).resolve().parent
DEST=HERE/'results'

def table(path,rows):
 rows=list(rows)
 if not rows:return
 fields=sorted(set().union(*(r.keys() for r in rows)))
 opener=gzip.open if path.suffix=='.gz' else open
 with opener(path,'wt',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)

def flatten(r):
 out={k:v for k,v in r.items() if not isinstance(v,(dict,list))}
 for section in ('metrics','inferred','alternate'):
  vals=r.get(section)
  if not vals:continue
  for k,v in vals.items():
   if isinstance(v,list):
    for i,x in enumerate(v):out[section+'_'+k+'_'+str(i)]=x
   else:out[section+'_'+k]=v
 return out

def main():
 root=Path(OUT);DEST.mkdir(exist_ok=True)
 allrows=[]
 for arm in ('P0','A','B','C','D'):
  files=sorted((root/'evaluation'/arm).glob('*.jsonl'))
  assert len(files)==(16 if arm=='P0' else 32),(arm,len(files))
  for p in files:
   rows=[json.loads(l) for l in p.read_text().splitlines()]
   assert len(rows)==21,(p,len(rows))
   allrows.extend(flatten(r) for r in rows)
  shutil.copy(root/'evaluation'/arm/'panel.json',DEST/'panel.json')
 table(DEST/'per_motion.csv.gz',allrows)
 stats=json.loads((root/'statistics.json').read_text())
 with gzip.open(DEST/'statistics.json.gz','wt') as f:json.dump(stats,f,separators=(',',':'))
 for key in ('means','paired','cfg_effects'):
  rows=[]
  for r in stats[key]:
   r=dict(r)
   if 'ci95' in r:r['ci_low'],r['ci_high']=r.pop('ci95')
   rows.append(r)
  table(DEST/(key+'.csv.gz'),rows)
 for arm in ('A','B','C','D'):
  dest=DEST/'training'/arm;dest.mkdir(parents=True,exist_ok=True)
  for name in ('config.json','training.jsonl','completion.json'):shutil.copy(root/arm/name,dest/name)
 for name in ('training_audit.json','category_paired.csv'):shutil.copy(root/name,DEST/name)
 print('Packaged',len(allrows),'generated source/draw records')
if __name__=='__main__':main()
