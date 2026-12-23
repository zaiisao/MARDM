"""Supplement panel.score with absolute movement and bone lengths."""
import argparse,csv
import numpy as np,torch
from common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,nargs='+',required=True);p.add_argument('--arms',nargs='+',default=['native','cawd','motion67']);p.add_argument('--device',default='cuda:0');p.add_argument('--out',required=True);a=p.parse_args()
 torch.set_num_threads(1);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 for step in a.steps:
  for arm in a.arms:
   for pn,rows in panels():
    dest=out/f'movement_{arm}_{step:05d}_{pn}.csv'
    if dest.exists():continue
    model=load_model(arm,step,a.device);mu,sd=stats(arm);records=[]
    with torch.no_grad():
     for mid,raw in rows:
      ref=panel.ric(raw.astype('float64'))
      y=unnormalize(model(normalized(raw,arm,mu,sd,a.device)),arm,mu,sd)
      try:
       pred=world(y,arm)
       _,_,_,_,swing=panel.refdata(ref)
       def measure(w):
        v=np.diff(w,axis=0)*20;bone=panel.bones(w)
        fv=np.linalg.norm(np.diff(panel.support(w)[...,[0,2]],axis=0),axis=-1)*20
        return dict(root_travel_m=np.linalg.norm(v[:,0][:,[0,2]],axis=-1).sum()/20,
                    root_speed_m_s=np.linalg.norm(v[:,0][:,[0,2]],axis=-1).mean(),
                    body_speed_m_s=np.linalg.norm(v,axis=-1).mean(),
                    upper_speed_m_s=np.linalg.norm(v[:,12:22],axis=-1).mean(),
                    swing_speed_m_s=fv[swing].mean() if swing.any() else np.nan,
                    shin_length_cm=bone[:,[6,7]].mean()*100,
                    foot_length_cm=bone[:,[9,10]].mean()*100)
       row=measure(pred);refm=measure(ref)
       row.update({k+'_ref':v for k,v in refm.items()})
       row['status']='ok'
      except (ArithmeticError,ValueError) as e:row={'status':'error:'+str(e)}
      records.append(dict(arm=arm,step=step,panel=pn,motion_id=mid,**row))
    keys=list(dict.fromkeys(k for r in records for k in r))
    with dest.open('x',newline='') as f:
     w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(records)
    print(arm,step,pn,flush=True)
if __name__=='__main__':main()
