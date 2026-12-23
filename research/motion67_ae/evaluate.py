"""Evaluate identical historical source windows in world coordinates."""
import argparse,csv
from pathlib import Path
import torch,numpy as np
from common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,nargs='+',default=[1000,2000,5000,10000]);p.add_argument('--arms',nargs='+',default=['native','cawd','motion67']);p.add_argument('--device',default='cuda:0');p.add_argument('--out',required=True);a=p.parse_args()
 torch.set_num_threads(1);out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
 for step in a.steps:
  for arm in a.arms:
   if all((out/f'{arm}_{step:05d}_{p}.csv').exists() for p in ['primary','secondary']):continue
   model=load_model(arm,step,a.device);mu,sd=stats(arm)
   for pname,rows in panels():
    records=[]
    for mid,raw in rows:
     ref=panel.ric(raw.astype('float64'))
     with torch.no_grad():
      x=normalized(raw,arm,mu,sd,a.device);y=unnormalize(model(x),arm,mu,sd)
      try:
       w=world(y,arm)
       if not np.isfinite(w).all():raise ValueError('nonfinite')
       score=panel.score(w,ref);score['status']='ok'
      except (ArithmeticError,ValueError) as e:score={'status':'error:'+str(e)}
     records.append(dict(arm=arm,step=step,panel=pname,motion_id=mid,length=len(raw),**score))
    file=out/f'{arm}_{step:05d}_{pname}.csv'
    keys=list(dict.fromkeys(k for r in records for k in r))
    with file.open('x',newline='') as f:
     w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(records)
   print(arm,step,'done',flush=True)
if __name__=='__main__':main()
