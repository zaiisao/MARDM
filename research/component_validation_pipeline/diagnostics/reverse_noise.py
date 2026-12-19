"""Compare actual native reverse inputs to moments of the forward-noised reference proxy."""
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *

@torch.inference_mode()
def main():
 device=seed_device();z=dict(np.load(STORE/'plans_24.npz'));rows=panel(24);result=[]
 ix=[0,3,6,9,12,15,18]
 for which in ('P0','J3'):
  model,post,ae=models(device,which)
  for start in range(0,len(ix),4):
   ii=ix[start:start+4];l=torch.tensor(z['lengths'][ii],device=device)
   x=torch.tensor(z['x'][ii],device=device);target=ae.encode(x).permute(0,2,1)
   g=torch.tensor(z['geometry'][ii],device=device).reshape(-1,12)
   s=torch.tensor(z['states'][ii],device=device)[:,:,:int(l.max())]
   caps=[rows[i]['caption'] for i in ii];seed(SEED+start)
   pri=torch.rand(len(ii),int((l//4).max()),device=device)
   forward=model.forward_with_CFG;pm=model.DiffMLPs.gen_diffusion.p_mean_variance
   stage=[-1];current={}
   def wrap_forward(*args,**kw):
    stage[0]+=1;current['mask']=kw['mask'];return forward(*args,**kw)
   def wrap_pm(fn,x,t,*args,**kw):
    ans=pm(fn,x,t,*args,**kw);ti=int(t[0]);m=current['mask']
    if stage[0] in (0,8,17) and ti in (0,25,49):
     tar=target[m];a=float(model.DiffMLPs.gen_diffusion.alphas_cumprod[ti])
     v=x[:len(tar)];pred=ans['pred_xstart'][:len(tar)]
     ids=m.nonzero()[:,0]
     for k,i in enumerate(ii):
      sub=ids==k
      if not sub.any():continue
      tt=tar[sub];vv=v[sub];pp=pred[sub]
      result.append(dict(model=which,source=i,mar=stage[0],t=ti,actual_mean=float(vv.mean()),
       actual_sd=float(vv.std()),proxy_mean=float(tt.mean()*a**.5),
       proxy_sd=float((a*tt.var(unbiased=False)+(1-a))**.5),
       clean_mse=float((pp-tt).square().mean())))
    return ans
   with patch.object(model,'forward_with_CFG',wrap_forward),patch.object(model.DiffMLPs.gen_diffusion,'p_mean_variance',wrap_pm):
    model.generate(caps,l//4,18,1,geometry=g,contact_states=s,initial_priorities=pri)
 dump(STORE/'reverse_noise.json',dict(rows=result,
  caveat='Actual native reverse state moments compared with analytic marginal moments of q(x_t|reference); not a measurement of exposure bias. Generated context and reference pairing differ.'))
 print('reverse noise complete',flush=True)
if __name__=='__main__':main()
