"""Evaluate the scoped two-source latent fit on other coherent source motions."""
from native_capacity_ladder import prepare
from generator import setup
from structured_posterior_fit import observe_y
from diagnostics.motion_metrics import event_error
from common import *

@torch.inference_mode()
def main():
 d,model,post,ae=setup();examples,m,sd=prepare(d,model,post,ae,count=8)
 examples=[e for e in examples if e['id'] not in ('013673','009240')]
 caption='A person moves on a level floor.'
 txt=model.encode_text([caption]);model.encode_text=lambda caps:txt.expand(len(caps),-1)
 records={}
 for ex in examples:
  _,_,_,_,tr,sw,pen=observe_y(ex['x'],ex['l'],ex['st'],ex['g'],m,sd)
  records[ex['id']]=dict(reference=dict(root=float(tr[0]),swing=float(sw[0]),penetration=float(pen[0])),arms={})
 for arm in ('P0','latent_only'):
  if arm=='latent_only':
   model.load_state_dict(torch.load(STORE/'native_teacher_latent_only.pt',map_location=d,weights_only=True),strict=False)
  for ex in examples:
   vals=[]
   for seed in (4501,4502):
    torch.manual_seed(seed)
    z=model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),contact_states=ex['st'][:,:,:64])
    yy=torch.nn.functional.pad(ae.decode(z),(0,0,0,132))
    lo,j,_,sp,tr,sw,pen=observe_y(yy,ex['l'],ex['st'],ex['g'],m,sd)
    e,f=event_error((ex['st'][0,:,:64]!=0).cpu().numpy(),(lo[0,:,:64].abs()<=.04).cpu().numpy())
    vals.append(dict(seed=seed,event_error_s=e,event_f1=f,stick_cm_s=float(sp[0]*100),
     root=float(tr[0]),swing=float(sw[0]),penetration=float(pen[0]),motion_mse=float((yy[:,:64]-ex['x'][:,:64]).square().mean())))
   records[ex['id']]['arms'][arm]=vals
 keys=('event_error_s','event_f1','stick_cm_s','root','swing','penetration','motion_mse')
 paired={k:ci([np.mean([v[k] for v in r['arms']['latent_only']])-np.mean([v[k] for v in r['arms']['P0']]) for r in records.values()]) for k in keys}
 out=dict(n_sources=len(records),records=records,paired_candidate_minus_P0=paired,
  scope='Source-disjoint from the two fitted sources, selected by prior feasibility contract. These are training-set sources, not an untouched validation set. Two matched seeds averaged within source.')
 dump(HERE/'results/native_teacher_source_transfer.json',out);print(json.dumps(paired),flush=True)
if __name__=='__main__':main()
