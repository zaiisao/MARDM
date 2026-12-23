"""List paired source regressions at the final checkpoint."""
import argparse,csv,json
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
 root=Path(__file__).parent/'results';result=[]
 for panel in ['primary','secondary']:
  def load(arm):
   with (root/f'{arm}_10000_{panel}.csv').open() as f:return {r['motion_id']:r for r in csv.DictReader(f)}
  x,y=load('motion67'),load('cawd')
  for metric in ['drift_err','jitter_err','rootvel','bone','footvel']:
   rr=[]
   for mid in sorted(x.keys()&y.keys()):
    if x[mid]['status']!='ok' or y[mid]['status']!='ok':continue
    try:d=float(x[mid][metric])-float(y[mid][metric])
    except (ValueError,KeyError):continue
    if d==d:rr.append(dict(motion_id=mid,delta=d))
   result.append(dict(panel=panel,metric=metric,worst=sorted(rr,key=lambda r:-r['delta'])[:5]))
 with Path(a.out).open('x') as f:json.dump(result,f,indent=2)
if __name__=='__main__':main()
