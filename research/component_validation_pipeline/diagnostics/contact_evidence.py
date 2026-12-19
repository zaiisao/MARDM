"""Held-out composite contact evidence, path plausibility and tolerance sensitivity."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from cv_stats import ci
from diagnostics.components import text_encoder,encode
from models.foot_contact.chain import chain_log_partition_forward,exact_edge_marginals,path_log_prob

@torch.inference_mode()
def main():
 device=seed_device();post=models(device,generator=False);cl=text_encoder(device)
 z=dict(np.load(STORE/'plans_64.npz'));rows=panel(64);sc=post.scales()
 variants={'base':{}}
 for group,keys in [('height',('air_height_sd','contact_height_sd')),
                    ('pitch',('flat_pitch_sd','other_pitch_sd')),
                    ('velocity',('stick_speed_sd','slide_speed_sd','free_speed_sd'))]:
  for factor in (.5,2.):
   variants[f'{group}_sd_x{factor:g}']={k:sc[k]*factor for k in keys}
 out=[]
 for start in range(0,64,4):
  ix=slice(start,start+4);x=torch.tensor(z['x'][ix],device=device)
  l=torch.tensor(z['lengths'][ix],device=device);j,a,t,side=feet(x,l,torch.tensor(z['mean'],device=device),torch.tensor(z['std'],device=device))
  fl=l.repeat_interleave(2);g=torch.tensor(z['geometry'][ix],device=device).reshape(-1,6)
  txt=encode(cl,[r['caption'] for r in rows[ix]],device).repeat_interleave(2,0)
  init,edge=post.contact_prior(txt,g,side,a.shape[1])
  good=torch.tensor(z['states'][ix],device=device).reshape(-1,a.shape[1])
  shifted=torch.tensor(z['shifted'][ix],device=device).reshape_as(good)
  shuffled=torch.tensor(z['shuffled'][ix],device=device).reshape_as(good)
  for name,change in variants.items():
   scales=dict(sc);scales.update(change)
   frame,vel=post.compatibility(a,t,g,fl,scales=scales)
   logz=chain_log_partition_forward(init,frame,edge+vel,fl)
   gamma,xi=exact_edge_marginals(init,frame,edge+vel,fl)
   valid=torch.arange(frame.shape[1],device=device)[None]<fl[:,None]
   ev=(gamma*frame).sum(-1)*valid
   ee=(xi*vel).sum((-1,-2))
   ep=(xi*edge).sum((-1,-2))
   ent=-(gamma.clamp_min(1e-12).log()*gamma).sum(-1)*valid
   score={}
   for label,path in [('posterior',good),('shifted',shifted),('shuffled',shuffled)]:
    score[label]=(path_log_prob(init,edge,frame,vel,path,fl)-logz)/fl
   scalars=dict(logz=logz/fl,frame_expected=ev.sum(-1)/fl,
    velocity_expected=ee.sum(-1)/(fl-1),transition_expected=ep.sum(-1)/(fl-1),
    entropy=ent.sum(-1)/fl,posterior_path=score['posterior'],
    shifted_path=score['shifted'],shuffled_path=score['shuffled'])
   for i,r in enumerate(rows[ix]):
    out.append(dict(source=start+i,category=r['category'],variant=name,
     **{k:float(v[2*i:2*i+2].mean()) for k,v in scalars.items()}))
 dump(STORE/'contact_evidence_cases.json',out)
 summary={}
 for name in variants:
  rs=[r for r in out if r['variant']==name];base={r['source']:r for r in out if r['variant']=='base'}
  summary[name]={k:ci([r[k] for r in rs]) for k in rs[0] if k not in ('source','category','variant')}
  summary[name]['logz_minus_base']=ci([r['logz']-base[r['source']]['logz'] for r in rs])
  summary[name]['posterior_minus_shifted']=ci([r['posterior_path']-r['shifted_path'] for r in rs])
 dump(HERE/'results'/'contact_evidence.json',dict(summary=summary,
  scope='Per-foot nats/frame for fixed sampled geometry and paths. Composite observation partition includes Gaussian normalizers; tolerance changes alter density units/normalizers. Shifted/shuffled are interventions, not ground truth.'))
 print('contact evidence complete',flush=True)
if __name__=='__main__':
 main()
 dump(STORE/'contact_evidence_complete.json',dict(stage='contact_evidence'))
