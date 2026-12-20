"""Reuse the expanded native training cache with explicit physical features."""
from common import *
from native_oracle_scale import load_z
from native_absolute_event_fit import height_features
from native_event_fit import decode
from physical_target_projected import decoder

@torch.no_grad()
def load_structured():
 d=device();z=load_z()
 files=sorted((STORE/'native_head_extra').glob('*.pt'));assert len(files)==96
 ae=decoder().to(d);parts=[]
 for path in files:
  raw=torch.load(path,map_location='cpu',weights_only=True)
  part={k:raw[k].to(d) for k in ('x','states','target','f','geometry','length')}
  lo=decode(ae,part['x'],part['length'],part['states'],
   part['geometry'],z['m'],z['sd'])[0]
  part['hf']=height_features(lo,part['states'],part['length']);part['ids']=raw['ids'];parts.append(part)
 for k in ('x','states','target','f','hf','geometry','length'):
  z[k]=torch.cat((z[k],torch.cat([p[k] for p in parts])))
 z['ids'] += [i for p in parts for i in p['ids']]
 assert len(z['ids'])==len(set(z['ids']))==512
 return z
