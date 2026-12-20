"""Evaluate the fixed output stream with text-sampled geometry and contact paths."""
from common import *
from generator import setup
from physical_output_stream import install
from cv_stats import sample_chain
from physical import observations
from physical_native import bone_error
from diagnostics.motion_metrics import metrics
from utils.evaluators import MotionCLIP
from contextlib import nullcontext
import argparse

@torch.inference_mode()
def main():
 torch.set_num_threads(2);d,model,post,ae=setup()
 w=torch.load(STORE/'native_commit_calibrated.pt',map_location=d,weights_only=True)
 clip=MotionCLIP(67)
 clip.load_state_dict(torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar',map_location='cpu',weights_only=False)['contrast_model'])
 clip.to(d).eval().requires_grad_(False)
 bp=ROOT/'research/component_validation_pipeline/manifests'
 em=torch.tensor(read(bp/'eval_mean.json'),device=d).float();es=torch.tensor(read(bp/'eval_std.json'),device=d).float()
 rows=read(HERE/'manifests/physical_confirmation_F.json')['rows'];sc=read(baseline.STORE/'scales_64.json')
 folder=STORE/'text_prior_native_F_batches';folder.mkdir(exist_ok=True)
 records=[];obsall={k:[] for k in ('baseline','repair')}
 for start in range(0,len(rows),4):
  path=folder/f'{start:04d}.json';op=folder/f'{start:04d}.npz'
  if path.exists() and op.exists():
   records.extend(read(path))
   with np.load(op) as f:
    for k in obsall:obsall[k].append(f[k])
   continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  txt=model.encode_text(caps).repeat_interleave(2,0);side=torch.arange(2,device=d).repeat(len(rr));fl=l.repeat_interleave(2)
  rng=torch.Generator(device=d).manual_seed(2026123100+start)
  mu,ch=post.geometry_population(txt,side);g=mu+torch.einsum('bij,bj->bi',ch,torch.randn(mu.shape,device=d,generator=rng))
  ini,edge=post.contact_prior(txt,g,side,196)
  crng=torch.Generator().manual_seed(2026123100+start)
  st=sample_chain(ini.cpu(),torch.zeros(len(txt),196,7),edge.cpu(),fl.cpu(),1,crng)[0].reshape(len(rr),2,196).to(d)
  results={};batchobs={};base_y=None
  for label in ('baseline','repair'):
   torch.manual_seed(2026123100+start)
   with (install(model,st,g,ae,m,sd,w) if label=='repair' else nullcontext()) as finish:
    lat=model.generate(caps,l//4,18,1,geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())])
    if label=='repair':lat=finish(lat)
   yy=ae.decode_for_valid_lengths(lat,l//4)
   yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
   if label=='baseline':base_y=yy
   mot=clip.encode_motion((yy*sd+m-em)/es,l);text=clip.encode_text(caps)
   sim=torch.nn.functional.cosine_similarity(mot,text)
   contrast=sim-torch.nn.functional.cosine_similarity(mot,text.roll(1,0))
   gc=g.reshape(-1,2,6).cpu();lc,mc,sdc,stc=l.cpu(),m.cpu(),sd.cpu(),st.cpu()
   obs,mov=observations(yy.cpu(),lc,mc,sdc,gc,stc,sc);obs[:,0]+=start
   obsall[label].append(obs.astype('float32'));batchobs[label]=obs.astype('float32')
   extra=metrics(yy.cpu(),lc,mc,sdc,gc,stc)
   bones=bone_error(yy,base_y,l,m,sd)
   results[label]=[dict(**v,penetration_max_m=e['penetration_max_m'],event_error_s=e['event_error_s'],
    text_cosine=float(c),text_contrast=float(t),bone_rms_m=b) for v,e,c,t,b in zip(mov,extra,sim,contrast,bones)]
  batch=[dict(id=r['source_id'],**{k:v[i] for k,v in results.items()}) for i,r in enumerate(rr)]
  np.savez_compressed(op,**batchobs);dump(path,batch);records.extend(batch)
  print(start+len(rr),'/',len(rows),flush=True)
 keys=list(records[0]['baseline'])
 paired={k:ci([r['repair'][k]-r['baseline'][k] for r in records if r['repair'][k] is not None and r['baseline'][k] is not None]) for k in keys}
 red=ci([1-r['repair']['stick_cm_s']/r['baseline']['stick_cm_s'] for r in records if r['baseline']['stick_cm_s'] and r['repair']['stick_cm_s'] is not None])
 margins={k:ci([r['repair'][k]-.9*r['baseline'][k] for r in records if r['repair'][k] is not None and r['baseline'][k] is not None]) for k in ('root_travel_m','swing_speed')}
 out=dict(n=len(records),paired=paired,stick_reduction=red,movement_margin=margins,
  scope='Text-sampled geometry and paths, matched native CFG1. Plans are not independent truth.')
 out['gate_pass']=bool(red['mean']>=.1 and red['ci95'][0]>0 and paired['episode_cm']['ci95'][1]<=0 and
  paired['penetration_max_m']['ci95'][1]<=.01 and paired['text_cosine']['ci95'][0]>=-.02 and
  paired['event_error_s']['ci95'][1]<=.05 and paired['bone_rms_m']['ci95'][1]<=.005 and all(v['mean']>=0 for v in margins.values()))
 for k,v in obsall.items():np.savez_compressed(STORE/f'physical_native_output_stream_confirmation_F_{k}_observations.npz',observations=np.concatenate(v))
 dump(STORE/'text_prior_native_F_cases.json',records);dump(HERE/'results/text_prior_native_F.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
