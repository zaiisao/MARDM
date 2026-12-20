"""Measure causal native generator response to changed loading plans."""
from common import *
from contact_loading_prior_native import category
from repairs.contact_loading_prior import load_weights,loading_bias,sample_paths
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.inference import recover_world_joints
import torch.nn.functional as F

def low_height(y,l,m,sd,g):
 j=recover_world_joints(y,l,m,sd)
 a=j[:,:40,[7,8]].transpose(1,2).contiguous()
 t=j[:,:40,[10,11]].transpose(1,2).contiguous()
 return support_point_positions(a.reshape(-1,40,3),t.reshape(-1,40,3),g.reshape(-1,6))[...,1].amin(-1).reshape(-1,2,40)

@torch.inference_mode()
def main():
 d=device();model,post,ae=baseline.models(d,'P0')
 rows=read(HERE/'manifests/splits.json')['splits']['development']
 rrall=[dict(r,category=category(r['caption']),frames=40) for r in rows
         if r['frames']>=40 and category(r['caption']) is not None][:24]
 w=load_weights(d);records=[]
 for start in range(0,len(rrall),4):
  rr=rrall[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  _,a,t,side=baseline.feet(x,l,m,sd)
  g,_=post.geometry_encoder(a,t,l.repeat_interleave(2),side);gc=g.reshape(-1,2,6)
  txt=model.encode_text(caps).repeat_interleave(2,0)
  ini,ed=post.contact_prior(txt,g,side,40);ini=ini.reshape(-1,2,7);ed=ed.reshape(-1,2,39,7,7)
  u=torch.rand((len(rr),1,40),device=d,generator=torch.Generator(device=d).manual_seed(2026126801+start))
  bias=loading_bias(w,[r['category'] for r in rr],39)
  native=sample_paths(ini,ed,torch.zeros_like(bias),u)[:,0]
  tilt=sample_paths(ini,ed,bias,u)[:,0]
  # Preserve native fine states whenever the binary loading decision is unchanged.
  hybrid=torch.where((native>0)==(tilt>0),native,tilt)
  for seed in (2026126802,2026126803):
   heights={}
   for name,st in [('native',native),('tilted',tilt),('binary_only',hybrid)]:
    torch.manual_seed(seed+start)
    z=model.generate(caps,l//4,18,1,geometry=gc.reshape(-1,12),contact_states=st)
    yy=F.pad(ae.decode_for_valid_lengths(z,l//4),(0,0,0,156))
    heights[name]=low_height(yy,l,m,sd,gc)
   for i,r in enumerate(rr):
    entry=dict(id=r['source_id'],seed=seed,contrasts={})
    for name,st in [('tilted',tilt),('binary_only',hybrid)]:
     # Positive direction means newly airborne feet should rise.
     target=(st[i]==0).float()-(native[i]==0).float()
     dh=heights[name][i]-heights['native'][i]
     changed=target!=0
     entry['contrasts'][name]=dict(changed_fraction=float(changed.float().mean()),
      response_m=float((dh*target).sum()/target.square().sum()) if changed.any() else None,
      unchanged_rms_m=float(dh[~changed].square().mean().sqrt()) if (~changed).any() else None)
    records.append(entry)
 groups={}
 for r in records:groups.setdefault(r['id'],[]).append(r)
 result={}
 for name in ('tilted','binary_only'):
  result[name]={}
  for key in ('changed_fraction','response_m','unchanged_rms_m'):
   vals=[[r['contrasts'][name][key] for r in rs if r['contrasts'][name][key] is not None] for rs in groups.values()]
   result[name][key]=ci([np.mean(v) for v in vals if v])
 out=dict(n_sources=len(groups),summary=result,records=records,
  scope='Matched native DDPM/MAR noise, common geometry and text. Height is the minimum of three support points. Positive response means movement in the requested airborne direction. Hybrid isolates binary changes but may produce atypical fine-state transitions.')
 dump(HERE/'results/contact_loading_prior_response.json',out);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
