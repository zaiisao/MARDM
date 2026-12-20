"""Project the fitted readout along its fixed direction to training bounds."""
from common import *
from native_commit_fit import load,terms,decoder
@torch.no_grad()
def main():
 torch.set_num_threads(2);dev=torch.device('cuda:0')
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 d=load('train',dev);ae=decoder().to(dev)
 w=torch.load(STORE/'native_commit_fit_fit.pt',map_location=dev,weights_only=True)['w']
 def stats(alpha):
  rows=[]
  for i in range(0,len(d['x']),4):
   ix=np.arange(i,min(i+4,len(d['x'])))
   ratio,_,has,root,non,bd,tr,sw=terms(ae,d,w*alpha,ix)
   rows.append(torch.stack((ratio.clamp_min(0).sqrt(),root,non,bd,tr,sw,has.float()),1))
  a=torch.cat(rows)
  means=a.mean(0);means[0]=a[a[:,6]>0,0].mean()
  return means
 def ok(v):return bool(v[1]<=.005 and v[2]<=.005 and v[3]<=.01 and v[4]>=0 and v[5]>=0)
 full=stats(1.)
 if ok(full):alpha=1.;chosen=full
 else:
  lo,hi=0.,1.;chosen=stats(0.)
  for _ in range(12):
   mid=(lo+hi)/2;v=stats(mid)
   if ok(v):lo=mid;chosen=v
   else:hi=mid
  alpha=lo
 dest=STORE/'native_commit_fit_trust.pt';torch.save(dict(w=(w*alpha).cpu()),dest)
 out=dict(alpha=alpha,train_unprojected=full.cpu().tolist(),train_projected=chosen.cpu().tolist(),
  order=['speed_ratio','root_rms_m','noncontact_rms_m','bone_max_m','travel_margin','swing_margin','has_stick'],
  sha256=sha(dest),scope='One-dimensional train-only trust projection of the fixed fitted direction. Constraints use the original source-mean bounds. No development selection.')
 dump(HERE/'results/native_commit_trust.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
