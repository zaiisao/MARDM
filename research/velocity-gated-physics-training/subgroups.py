"""Paired category-specific effects for the prespecified motion strata."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
from analyze import interval
from vg_common import OUT
METRICS=('stick_cm_s','episode_displacement_cm','root_travel_m','swing_speed_m_s',
         'slide_speed_m_s','penetration_m','contact_timing_s','clip_cosine')
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default=OUT+'/evaluation')
 p.add_argument('--out',default=OUT+'/category_paired.csv');a=p.parse_args()
 root=Path(a.root);groups=defaultdict(lambda:defaultdict(list))
 for arm in ('P0','A','B','C','D'):
  for path in (root/arm).glob('*.jsonl'):
   for line in path.read_text().splitlines():
    r=json.loads(line)
    if r['weights']!='ema':continue
    for m in METRICS:
     v=r['metrics'].get(m,r.get(m))
     if v is not None:
      key=(arm,r['cfg'],r['condition'],r['category'],m)
      groups[key][r['motion_id'].lstrip('M')].append(v)
 with open(a.out,'w',newline='') as f:
  w=csv.writer(f,lineterminator="\n");w.writerow(('left','right','cfg','condition','category','metric','difference','ci_low','ci_high','n_sources'))
  for (arm,cfg,cond,cat,m),v in sorted(groups.items()):
   if arm!='C':continue
   for right in ('B','D','A','P0'):
    u=groups.get((right,cfg,cond,cat,m),{})
    ids=sorted(v.keys()&u.keys())
    if not ids:continue
    from statistics import mean
    q=interval([mean(v[i])-mean(u[i]) for i in ids])
    w.writerow((arm,right,cfg,cond,cat,m,q['mean'],*q['ci95'],q['n']))
if __name__=='__main__':main()
