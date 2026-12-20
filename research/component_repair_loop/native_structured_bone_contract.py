"""Test a fixed horizontal-root contract on the structured readout."""
from common import *
from native_absolute_event_fit import prepare
from native_oracle_distill_expanded import feat,predict
from native_oracle_horizontal_contract import decode,root_contract,observe_y
from physical_target_projected import decoder
from bone_contract import project
from physical_direct import NON
from diagnostics.motion_metrics import event_error
import argparse

@torch.no_grad()
def main(split):
 torch.set_num_threads(2);d=device();ae=decoder().to(d);z=prepare(split,d,ae)
 model=torch.load(STORE/'native_structured_expanded_fit.pt',map_location=d,weights_only=True)
 rows=[]
 for i in range(len(z['x'])):
  n=int(z['length'][i]//4);l=z['length'][i:i+1];g=z['geometry'][i:i+1];vals=[]
  for k in range(4):
   x=z['x'][i:i+1,k];st=z['states'][i:i+1,k];delta=torch.zeros_like(x)
   delta[0,:n]=predict(feat(z,i,k,n),model)
   y0=decode(ae,x,l);y=decode(ae,x+delta,l);yc=project(root_contract(y,y0),y0,z['m'],z['sd'])
   lo0,j0,b0,s0,t0,sw0,p0=observe_y(y0,l,st,g,z['m'],z['sd'])
   result={}
   for label,yy in [('unconstrained',y),('root_contract',yc)]:
    lo,j,b,s,t,sw,pen=observe_y(yy,l,st,g,z['m'],z['sd'])
    def rms(v):return float(v[0,:int(l[0])].square().mean().sqrt())
    ev=event_error((st[0,:,:int(l[0])]!=0).cpu().numpy(),(lo[0,:,:int(l[0])].abs()<=.04).cpu().numpy())
    result[label]=dict(event_f1=ev[1],event_error=ev[0],speed_ratio=float(s/s0.clamp_min(1e-6)),
     root=rms(j[:,:,0:1]-j0[:,:,0:1]),root_horizontal=rms((j[:,:,0:1]-j0[:,:,0:1])[...,[0,2]]),
     root_vertical=rms((j[:,:,0:1]-j0[:,:,0:1])[...,1:2]),
     non=rms(j[:,:,NON]-j0[:,:,NON]),bone=rms(b-b0),travel_margin=float(t-.9*t0),
     swing_margin=float(sw-.9*sw0),penetration=float(pen-p0))
   vals.append(result)
  rows.append(dict(id=z['ids'][i],plans=vals,**{label:{k:float(np.mean([v[label][k] for v in vals]))
   for k in vals[0][label]} for label in vals[0]}))
 stats={label:{k:ci([r[label][k] for r in rows]) for k in rows[0][label]} for label in ('unconstrained','root_contract')}
 a=stats['root_contract']
 ok=bool(a['event_f1']['mean']>=.5 and a['event_error']['mean']<=.1 and a['speed_ratio']['mean']<=1.05 and
  a['root']['mean']<=.005 and a['non']['mean']<=.005 and a['bone']['mean']<=.003 and
  a['travel_margin']['mean']>=0 and a['swing_margin']['mean']>=0 and a['penetration']['ci95'][1]<=.01)
 out=dict(n=len(rows),stats=stats,gate_pass=ok,scope='Decoded contract copies horizontal root channels and restores matched baseline bone lengths along edited bone directions. Cached diagnostic only.')
 dump(STORE/f'native_structured_bone_contract_{split}_cases.json',rows)
 dump(HERE/f'results/native_structured_bone_contract_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['calibration','development']);main(p.parse_args().split)
