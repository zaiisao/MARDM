"""Train-only calibration of the candidate physical readout's bone metric floor."""
from common import *
from native_event_physical_fit import load
from physical_target_projected import decoder
from physical_native import bone_error

@torch.no_grad()
def main():
 torch.set_num_threads(2);d=device();ae=decoder().to(d);z=load('calibration',d)
 w=torch.load(STORE/'native_event_physical_calibrated.pt',map_location=d,weights_only=True)['w']
 scales=(0.,.5,.75,1.);rows={str(a):[] for a in scales}
 for i in range(0,len(z['x']),4):
  ix=slice(i,i+4);x,f,l,st,g=[z[k][ix] for k in ('x','features','length','states','geometry')]
  valid=z['valid'][ix];m,sd=z['m'],z['sd']
  def decode(x):
   y=ae.decode_for_valid_lengths(x.transpose(1,2),l//4)
   return torch.nn.functional.pad(y,(0,0,0,196-y.shape[1]))
  y0=decode(x)
  for alpha in scales:
   y=decode(x+alpha*(f@w)*valid[...,None])
   rows[str(alpha)].extend(bone_error(y,y0,l,m,sd))
 stats={k:ci(v) for k,v in rows.items()}
 # A fixed finite set is used solely for conservative scaling, never for architecture search.
 eligible=[a for a in scales if a>0 and stats[str(a)]['ci95'][1]<=.0045]
 alpha=max(eligible) if eligible else None
 out=dict(bone_rms_m=stats,selected_scale=alpha,rule='Largest prespecified scale with upper 95% source-bootstrap bone RMS <=4.5mm on training calibration only.',
  scope='Bone metric includes baseline temporal deviation from its median bone lengths. No text calibration or confirmation sources.')
 if alpha is not None:
  dest=STORE/'native_event_physical_conservative.pt';torch.save(dict(w=(w*alpha).cpu()),dest);out['sha256']=sha(dest)
 dump(HERE/'results/native_physical_scale_screen.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
