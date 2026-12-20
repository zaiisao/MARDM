"""Calibrate a single absolute-event readout scale on disjoint training sources."""
from common import *
from native_absolute_event_fit import prepare
from native_event_fit import decode
from physical_target_projected import decoder
from diagnostics.motion_metrics import event_error

@torch.no_grad()
def main():
 d=device();ae=decoder().to(d);z=prepare('calibration',d,ae)
 w=torch.load(STORE/'native_absolute_event_fit_v2.pt',map_location=d,weights_only=True)['w']
 scales=(0.,.25,.5,.75,1.);out={}
 for alpha in scales:
  rows=[]
  for i in range(0,len(z['x']),2):
   x,f,st,h,g,l=[z[k][i:i+2] for k in ('x','hf','states','target','geometry','length')]
   mask=torch.arange(49,device=d)[None,None,:]<l[:,None,None]//4
   low,_,_,s,tr,sw,_=decode(ae,x+alpha*(f@w)*mask[...,None],l,st,g,z['m'],z['sd'])
   _,_,_,s0,tr0,sw0,_=decode(ae,x,l,st,g,z['m'],z['sd'])
   for j,n in enumerate(l.tolist()):
    ev=[event_error((st[j,k,:,:n]!=0).cpu().numpy(),(low[j,k,:,:n].abs()<=.04).cpu().numpy()) for k in range(4)]
    rows.append(dict(error=float(np.mean([v[0] for v in ev])),f1=float(np.mean([v[1] for v in ev])),
     speed=float((1-s[j]/s0[j].clamp_min(1e-6)).mean()),travel=float((tr[j]-.9*tr0[j]).mean()),
     swing=float((sw[j]-.9*sw0[j]).mean())))
  out[str(alpha)]={k:ci([r[k] for r in rows]) for k in rows[0]}
 def ok(a):
  v=out[str(a)]
  return v['error']['mean']<=.1 and v['f1']['mean']>=.5 and v['speed']['mean']>=-.05 and v['travel']['mean']>=0 and v['swing']['mean']>=0
 eligible=[a for a in scales if a>0 and ok(a)]
 alpha=max(eligible) if eligible else None
 result=dict(scales=out,selected_scale=alpha,rule='Largest prespecified scale meeting unchanged event, speed and motion screens on 16 disjoint training calibration sources.')
 if alpha is not None:
  path=STORE/'native_absolute_event_calibrated_v2.pt';torch.save(dict(w=(w*alpha).cpu()),path);result['sha256']=sha(path)
 dump(HERE/'results/native_absolute_event_calibration_v2.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
