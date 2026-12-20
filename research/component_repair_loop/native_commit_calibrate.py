"""Calibrate a fixed readout direction on disjoint training sources."""
from common import *
from native_commit_fit import load,terms,decoder

@torch.no_grad()
def main():
 torch.set_num_threads(2);dev=torch.device('cuda:0')
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 d=load('calibration',dev);ae=decoder().to(dev)
 w=torch.load(STORE/'native_commit_fit_fit.pt',map_location=dev,weights_only=True)['w']
 rng=np.random.default_rng(20261231);boot=rng.integers(len(d['x']),size=(2000,len(d['x'])))
 def stats(alpha):
  rows=[]
  for i in range(0,len(d['x']),4):
   ix=np.arange(i,min(i+4,len(d['x'])))
   ratio,_,has,root,non,bd,tr,sw=terms(ae,d,w*alpha,ix)
   rows.append(torch.stack((ratio.clamp_min(0).sqrt(),root,non,bd,tr,sw,has.float()),1).cpu())
  a=torch.cat(rows).numpy()
  return dict(mean=a.mean(0),lower=np.quantile(a[boot].mean(1),.05,axis=0),upper=np.quantile(a[boot].mean(1),.95,axis=0))
 def ok(v):return bool(v['upper'][1]<=.005 and v['upper'][2]<=.005 and v['upper'][3]<=.01 and v['lower'][4]>=0 and v['lower'][5]>=0)
 full=stats(1.)
 if ok(full):alpha=1.;chosen=full
 else:
  lo,hi=0.,1.;chosen=stats(0.)
  for _ in range(12):
   mid=(lo+hi)/2;v=stats(mid)
   if ok(v):lo=mid;chosen=v
   else:hi=mid
  alpha=lo
 dest=STORE/'native_commit_calibrated.pt';torch.save(dict(w=(w*alpha).cpu()),dest)
 out=dict(alpha=alpha,unscaled={k:v.tolist() for k,v in full.items()},calibrated={k:v.tolist() for k,v in chosen.items()},
  columns=['speed_ratio','root_rms_m','noncontact_rms_m','bone_max_m','travel_margin','swing_margin','has_stick'],
  sha256=sha(dest),scope='One-sided 95% source-bootstrap preservation bounds on 32 disjoint training calibration sources. Single scalar projection, not a direction search.')
 dump(HERE/'results/native_commit_calibration.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
