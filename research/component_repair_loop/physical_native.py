"""Matched native CFG1 screen for the frozen constrained physical readout."""
from common import *
from generator import setup
from physical_native_adapter import install
from physical_output_stream import install as install_stream
from contextlib import nullcontext
from cv_stats import sample_chain
from physical import observations
from diagnostics.motion_metrics import metrics
from utils.evaluators import MotionCLIP
from models.foot_contact.inference import recover_world_joints
from utils.motion_process import t2m_kinematic_chain
BONES=torch.tensor(sorted({tuple(sorted((a,b))) for ch in t2m_kinematic_chain for a,b in zip(ch[:-1],ch[1:])}))
def bone_error(x,ref,l,m,sd):
 j=recover_world_joints(x,l,m,sd);r=recover_world_joints(ref,l,m,sd)
 def lengths(z):return (z[:,:,BONES[:,0]]-z[:,:,BONES[:,1]]).norm(dim=-1)
 a,b=lengths(j),lengths(r)
 return [float((a[i,:n]-b[i,:n].median(0).values).square().mean().sqrt()) for i,n in enumerate(l.tolist())]
import argparse

@torch.inference_mode()
def main(split,candidate="legacy"):
 tag='' if candidate=='legacy' else candidate+'_'
 marker=HERE/f'results/physical_native_{tag}{split}.json'
 if marker.exists():return
 d,model,post,ae=setup()
 weight_file={'legacy':'physical_velocity_features_constrained.pt','native_commit':'native_commit_fit_fit.pt','calibrated':'native_commit_calibrated.pt','output_stream':'native_commit_calibrated.pt'}[candidate]
 w=torch.load(STORE/weight_file,map_location=d,weights_only=True)
 clip=MotionCLIP(67)
 clip.load_state_dict(torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar',map_location='cpu',weights_only=False)['contrast_model'])
 clip.to(d).eval().requires_grad_(False)
 bp=ROOT/'research/component_validation_pipeline/manifests'
 em=torch.tensor(read(bp/'eval_mean.json'),device=d).float();es=torch.tensor(read(bp/'eval_std.json'),device=d).float()
 sc=read(baseline.STORE/'scales_64.json')
 rows=(read(HERE/'manifests/physical_confirmation_D.json')['rows'] if split=='confirmation_D' else read(HERE/'manifests/splits.json')['splits']['development' if split=='development_last' else split][:24])
 cache=STORE/f'physical_native_{tag}{split}_batches';cache.mkdir(exist_ok=True)
 records=[];observations_by_label={k:[] for k in ('baseline','repair')}
 for start in range(0,len(rows),4):
  path=cache/f'{start:04d}.json';op=cache/f'{start:04d}.npz'
  if path.exists() and op.exists():
   records.extend(read(path))
   with np.load(op) as saved:
    for label in observations_by_label:observations_by_label[label].append(saved[label])
   continue
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);caps=[r['caption'] for r in rr]
  _,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  txt=model.encode_text(caps).repeat_interleave(2,0);g,_=post.geometry_encoder(a,t,fl,side)
  frame,vel=post.compatibility(a,t,g,fl);ini,edge=post.contact_prior(txt,g,side,a.shape[1])
  rng=torch.Generator().manual_seed(2026122300+start)
  st=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,rng)[0].reshape(len(rr),2,196).to(d)
  results={};batch_obs={}
  for label in ('baseline','repair'):
   torch.manual_seed(2026122300+start)
   ctx=(install_stream(model,st,g,ae,m,sd,w) if candidate=='output_stream' else
    install(model,st,g,ae,m,sd,w,timestep=0 if candidate!='legacy' or split in ('development_last','confirmation_D') else 49)) if label=='repair' else nullcontext()
   with ctx as finish:
    lat=model.generate(caps,l//4,18,1,geometry=g.reshape(-1,12),contact_states=st[:,:,:4*int((l//4).max())])
    if candidate=='output_stream' and label=='repair':lat=finish(lat)
   yy=ae.decode_for_valid_lengths(lat,l//4)
   yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
   sim=torch.nn.functional.cosine_similarity(clip.encode_motion((yy*sd+m-em)/es,l),clip.encode_text(caps)).cpu()
   lc,mc,sdc,gc,stc=l.cpu(),m.cpu(),sd.cpu(),g.reshape(-1,2,6).cpu(),st.cpu()
   obs,mov=observations(yy.cpu(),lc,mc,sdc,gc,stc,sc)
   obs[:,0]+=start;observations_by_label[label].append(obs);batch_obs[label]=obs.astype('float32')
   extra=metrics(yy.cpu(),lc,mc,sdc,gc,stc)
   bones=bone_error(yy.cpu(),x.cpu(),lc,mc,sdc)
   results[label]=[dict(**v,penetration_max_m=e['penetration_max_m'],event_error_s=e['event_error_s'],
      text_cosine=float(c),bone_rms_m=b) for v,e,c,b in zip(mov,extra,sim,bones)]
  batch=[dict(id=r['source_id'],**{k:v[i] for k,v in results.items()}) for i,r in enumerate(rr)]
  np.savez_compressed(op,**batch_obs);dump(path,batch);records.extend(batch);print(split,start+len(rr),'/',len(rows),flush=True)
 keys=tuple(records[0]['baseline'])
 paired={k:ci([r['repair'][k]-r['baseline'][k] for r in records if r['repair'][k] is not None and r['baseline'][k] is not None]) for k in keys}
 reduction=ci([1-r['repair']['stick_cm_s']/r['baseline']['stick_cm_s'] for r in records if r['baseline']['stick_cm_s'] is not None and r['baseline']['stick_cm_s']>1e-6 and r['repair']['stick_cm_s'] is not None])
 margins={k:ci([r['repair'][k]-.9*r['baseline'][k] for r in records if r['repair'][k] is not None and r['baseline'][k] is not None]) for k in ('root_travel_m','swing_speed')}
 out=dict(split=split,n=len(records),paired=paired,stick_reduction=reduction,movement_margin=margins,
  scope='Native DDPM 50 steps, MAR18, CFG1. Fixed P3 geometry and posterior paths, matched random streams. Source bootstrap. No independent physical contact truth.',readout_timestep=0 if candidate!='legacy' or split in ('development_last','confirmation_D') else 49)
 out['gate_pass']=bool(reduction['mean']>=.1 and reduction['ci95'][0]>0 and
  paired['episode_cm']['ci95'][1]<=0 and paired['penetration_max_m']['ci95'][1]<=.01 and
  paired['text_cosine']['ci95'][0]>=-.02 and paired['event_error_s']['ci95'][1]<=.05 and
  paired['bone_rms_m']['ci95'][1]<=.005 and
  all(v['mean']>=0 for v in margins.values()))
 for label,arr in observations_by_label.items():
  if arr:np.savez_compressed(STORE/f'physical_native_{tag}{split}_{label}_observations.npz',observations=np.concatenate(arr).astype('float32'))
 dump(STORE/f'physical_native_{tag}{split}_cases.json',records);dump(marker,out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','development_last','confirmation_D']);p.add_argument('--candidate',choices=['legacy','native_commit','calibrated','output_stream'],default='legacy');a=p.parse_args();main(a.split,a.candidate)
