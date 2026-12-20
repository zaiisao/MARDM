"""Test whether decoded contracts survive residual AE encoding into native latents."""
from common import *
from native_absolute_event_fit import prepare
from native_oracle_distill_expanded import feat,predict
from native_oracle_horizontal_contract import decode,root_contract,observe_y
from physical_target_projected import decoder
from bone_contract import project
from physical_direct import NON
from diagnostics.motion_metrics import event_error
import argparse

def encode_valid(ae,y,length):
 n=int(length[0]);z=ae.encode(y[:,:n]).transpose(1,2)
 return torch.nn.functional.pad(z,(0,0,0,49-z.shape[1]))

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
   y0=decode(ae,x,l);target=project(root_contract(decode(ae,x+delta,l),y0),y0,z['m'],z['sd'])
   encoded=encode_valid(ae,target,l)
   residual=x+encoded-encode_valid(ae,y0,l)
   outputs={'decoded_contract':target,'encoded':decode(ae,encoded,l),'residual_encoded':decode(ae,residual,l)}
   lo0,j0,b0,s0,t0,sw0,p0=observe_y(y0,l,st,g,z['m'],z['sd'])
   result={}
   for name,yy in outputs.items():
    lo,j,b,s,t,sw,pen=observe_y(yy,l,st,g,z['m'],z['sd'])
    def rms(v):return float(v[0,:int(l[0])].square().mean().sqrt())
    ev=event_error((st[0,:,:int(l[0])]!=0).cpu().numpy(),(lo[0,:,:int(l[0])].abs()<=.04).cpu().numpy())
    result[name]=dict(event_f1=ev[1],event_error=ev[0],speed_ratio=float(s/s0.clamp_min(1e-6)),
     root=rms(j[:,:,0:1]-j0[:,:,0:1]),non=rms(j[:,:,NON]-j0[:,:,NON]),bone=rms(b-b0),
     travel_margin=float(t-.9*t0),swing_margin=float(sw-.9*sw0),penetration=float(pen-p0))
   vals.append(result)
  rows.append(dict(id=z['ids'][i],plans=vals,**{name:{k:float(np.mean([v[name][k] for v in vals]))
   for k in vals[0][name]} for name in vals[0]}))
 stats={name:{k:ci([r[name][k] for r in rows]) for k in rows[0][name]} for name in rows[0] if name not in ('id','plans')}
 out=dict(n=len(rows),stats=stats,scope='Offline AE encoding of the decoded contract, direct and baseline-residual encoding. No native generation or training.')
 dump(STORE/f'structured_latent_transfer_{split}_cases.json',rows)
 dump(HERE/f'results/structured_latent_transfer_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['calibration','development']);main(p.parse_args().split)
