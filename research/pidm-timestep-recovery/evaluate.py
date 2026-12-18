"""Paired PIDM evaluation using the original 64-motion transfer protocol."""
import argparse, importlib.util, json, math, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('transfer',ROOT/'research/physical-likelihood-transfer/run_transfer_diagnostic.py')
T=importlib.util.module_from_spec(spec);spec.loader.exec_module(T)
from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from train_physmard import load_generator
from scipy import stats

def distribution(x):
 x=np.asarray(x,dtype=np.float64).reshape(-1);x=x[np.isfinite(x)]
 if not len(x):return {'n':0}
 return {'n':len(x),'mean':float(x.mean()),'sd':float(x.std()),'variance':float(x.var()),
         'rms':float(np.sqrt(np.mean(x*x))),
         'quantiles':dict(zip(('p01','p05','p50','p95','p99'),map(float,np.quantile(x,[.01,.05,.5,.95,.99]))))}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--coefficient',type=float,required=True)
 ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
 device=torch.device(a.device)
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.cuda.set_device(device);torch.set_num_threads(4)
 out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
 panel=json.loads(T.PANEL.read_text())['items'];rows=T.select_panel(panel)
 rz=np.load(T.REF,allow_pickle=False);ref=rz['normalized_motions'].astype(np.float32)
 em=torch.as_tensor(np.load(T.EM).astype(np.float32),device=device);es=torch.as_tensor(np.load(T.ES).astype(np.float32),device=device)
 tm=torch.as_tensor(np.load(T.DATA/'Mean.npy').astype(np.float32),device=device);ts=torch.as_tensor(np.load(T.DATA/'Std.npy').astype(np.float32),device=device)
 gm=json.loads(T.GMAN.read_text());p0=Path(gm['generator_checkpoint']);old=Path(gm['j3_checkpoint']);p3=Path(gm['corrected_p3_checkpoint']);aep=Path(gm['autoencoder'])
 posterior,_,_=T.load_posterior(old,p3,device);cal=T.scales(posterior)
 m=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,contact_conditioning=True,contact_attention_mode='aligned_local').to(device)
 load_generator(m,T.BASE,p0,'ema')
 ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
 m.load_state_dict(ck['ema_trainable'],strict=False)
 native={k:float(v) for k,v in cal.items()};del ck
 m.eval().requires_grad_(False)
 ae=AE_models['AE_Model'](input_width=67).to(device).eval().requires_grad_(False)
 ae.load_state_dict(torch.load(aep,map_location='cpu',weights_only=False)['ae'])
 old_model=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,contact_conditioning=True,contact_attention_mode='aligned_local').to(device)
 load_generator(old_model,T.BASE,p0,'ema')
 old_ck=torch.load(old,map_location='cpu',weights_only=False)
 old_model.load_state_dict(old_ck['ema_trainable'],strict=False);del old_ck
 old_model.eval().requires_grad_(False)
 from utils.evaluators import build_evaluators
 from utils.glove import GloVe, POS_enumerator
 te,me,move,clip=build_evaluators(67,'t2m',512,512,300,len(POS_enumerator),512,512,1024,
                                  '/disk1/jaehoon/MARDM/checkpoints',device)
 for net in (te,me,move,clip):net.to(device).eval().requires_grad_(False)
 glove=GloVe('/home/sogang/jaehoon/MARDM/glove','our_vab')
 embeddings={}
 def semantic(rs,pred,tag,slot):
  caps=[r['caption'] for r in rs];lens=np.array([int(r['frames']) for r in rs])
  x=torch.as_tensor(pred,device=device,dtype=torch.float32).clone()
  for j,n in enumerate(lens): x[j,int(n):]=0
  ml=torch.tensor(lens,dtype=torch.long)
  order=np.argsort(lens)[::-1].copy();inv=np.argsort(order)
  mv=move(x[order]).detach()
  motion_emb=me(mv,ml[order]//4)[inv].cpu().numpy()
  cm=clip.encode_motion(x,ml);ct=clip.encode_text(caps)
  cosine=torch.nn.functional.cosine_similarity(cm,ct,dim=-1).cpu().numpy()
  toks=[['sos/OTHER']+r['tokens'][:20]+['eos/OTHER'] for r in rs]
  caplens=np.array([len(t) for t in toks]);order=np.argsort(caplens)[::-1].copy();inv=np.argsort(order)
  words=[];pos=[]
  for tokens in toks:
   vectors=[glove[t] for t in tokens+['unk/OTHER']*(22-len(tokens))]
   words.append(np.stack([v[0] for v in vectors]));pos.append(np.stack([v[1] for v in vectors]))
  teout=te(torch.tensor(np.stack(words)[order],device=device,dtype=torch.float32),
           torch.tensor(np.stack(pos)[order],device=device,dtype=torch.float32),
           torch.tensor(caplens[order],dtype=torch.long))[inv].cpu().numpy()
  d=embeddings.setdefault(tag,[])
  for j,r in enumerate(rs):d.append((int(r['panel_index']),slot,motion_emb[j],teout[j],float(cosine[j])))
 conds=T.sample_conditions(rows,ref,posterior,m,em,es,device)
 groups={}
 for r in rows:groups.setdefault(int(r['panel_index'])//8,[]).append(r)
 pools={}; records=0
 def save(rs,pred,cond,source,slot,t,cfg):
  nonlocal records
  ids=[int(r['panel_index']) for r in rs];mf=max(int(r['frames']) for r in rs)
  ge,st=T.stack_condition(ids,conds,cond)
  evaluated=T.evaluate_batch(m,pred[:,:mf],[int(r['frames']) for r in rs],ge.cpu().numpy(),st.cpu().numpy(),cal,em,es,tm,ts,device)
  for r,(metric,fr) in zip(rs,evaluated):
   row=dict(panel_index=int(r['panel_index']),motion_id=r['motion_id'],category=r['category'],seed_slot=slot,
            condition_mode='teacher_conditioned' if cond=='teacher' else 'text_prior',source=source,
            generator_checkpoint='PIDM',generator_weights='ema',timestep=t,CFG=cfg,calibration='J3_common',**metric)
   f.write(json.dumps(row,allow_nan=False)+'\n');records+=1
   key='|'.join(map(str,(source,cond,t,cfg)))
   dest=pools.setdefault(key,{})
   stick=(fr['transition_class']==T.STICK)&fr['valid_velocity']
   for name,values in {'height_m':fr['height_m'],'height_z':fr['height_z'],'pitch_residual_rad':fr['pitch_residual_rad'],
                       'pitch_z':fr['pitch_z'],'stick_vx_m_s':fr['velocity_xz_m_s'][...,0][stick],
                       'stick_vz_m_s':fr['velocity_xz_m_s'][...,1][stick],
                       'stick_speed_m_s':fr['velocity_speed_cm_s'][stick]/100}.items():
    dest.setdefault(name,[]).append(np.asarray(values).reshape(-1))
 f=(out/'per_motion_results.jsonl').open('w')
 with torch.no_grad():
  for gi,rs0 in sorted(groups.items()):
   rs=sorted(rs0,key=lambda r:len(r['tokens'])+2,reverse=True)
   for slot in range(2): semantic(rs,ref[[int(r['panel_index']) for r in rs]],'recorded',slot)
  for gi,rs0 in sorted(groups.items()):
   rs=sorted(rs0,key=lambda r:len(r['tokens'])+2,reverse=True);ids=[int(r['panel_index']) for r in rs]
   for slot in range(2):
    seed=int(panel[gi*8]['paired_generation_seed'])+slot*T.SEED_STRIDE
    gen=torch.Generator(device=device).manual_seed(seed+41017)
    noise=torch.randn((len(rs),49,512),generator=gen,device=device)
    for t in T.TS:
     pred=T.run_proxy(m,ae,rs,conds,ref,t,noise,seed+53001,em,es,tm,ts,device,cal)
     save(rs,pred,'teacher','training_two_call_DDIM',slot,t,None)
    ml=max(int(r['frames']) for r in rs)//4
    gp=torch.Generator(device=device).manual_seed(seed+88013);priority=torch.rand((len(rs),ml),generator=gp,device=device)
    for cond,cfg in (('teacher',1.),('text',1.),('text',4.5)):
     pred=T.gen_batch(m,rs,conds,cond,cfg,seed,priority,device,ae,tm,ts,em,es)
     save(rs,pred,cond,'full_MAR_generation',slot,None,cfg)
     semantic(rs,pred,f'PIDM|{cond}|{cfg}',slot)
     oldpred=T.gen_batch(old_model,rs,conds,cond,cfg,seed,priority,device,ae,tm,ts,em,es)
     semantic(rs,oldpred,f'J3|{cond}|{cfg}',slot)
     if cond=='teacher' and cfg==1. and slot==0:
      ge,st=T.stack_condition(ids,conds,cond)
      vd=out/'visual_arrays';vd.mkdir(exist_ok=True)
      np.savez_compressed(vd/f'group_{gi:02d}.npz',new=pred,old=oldpred,geometry=ge.cpu().numpy(),
                          states=st.cpu().numpy(),indices=ids,lengths=[int(r['frames']) for r in rs])
   f.flush();print('completed panel group',gi,flush=True)
 f.close()
 semantic_results={}
 from scipy.linalg import sqrtm
 for tag,values in embeddings.items():
  values.sort(key=lambda x:(x[1],x[0]))
  byslot={}
  for slot in range(2):
   v=[x for x in values if x[1]==slot]
   mm=np.stack([x[2] for x in v]);tt=np.stack([x[3] for x in v])
   dist=np.linalg.norm(tt[:,None,:]-mm[None,:,:],axis=-1)
   ranks=np.argsort(dist,axis=1)
   byslot[str(slot)]={'n':len(v),'matching_distance':float(np.diag(dist).mean()),
      'r_precision':{str(k):float(np.mean(np.any(ranks[:,:k]==np.arange(len(v))[:,None],axis=1))) for k in (1,2,3)},
      'clip_cosine':float(np.mean([x[4] for x in v]))}
  semantic_results[tag]=byslot
 for tag,values in embeddings.items():
  for slot in range(2):
   x=np.stack([v[2] for v in sorted(values,key=lambda v:v[0]) if v[1]==slot]).astype(float)
   y=np.stack([v[2] for v in sorted(embeddings['recorded'],key=lambda v:v[0]) if v[1]==slot]).astype(float)
   xc=x-x.mean(0);yc=y-y.mean(0)
   fid=np.square(x.mean(0)-y.mean(0)).sum()+(np.square(xc).sum()+np.square(yc).sum())/(len(x)-1)-2*np.linalg.svd(xc@yc.T,compute_uv=False).sum()/(len(x)-1)
   semantic_results[tag][str(slot)]['fid_to_recorded']=float(max(0.,fid))
   semantic_results[tag][str(slot)]['diversity']=float(np.linalg.norm(x[:,None]-x[None,:],axis=-1)[np.triu_indices(len(x),1)].mean())
 np.savez_compressed(out/'semantic_embeddings.npz',**{tag.replace('|','_')+'_'+kind:np.stack([x[idx] for x in vals])
   for tag,vals in embeddings.items() for kind,idx in [('motion',2),('text',3)]})
 (out/'semantic_metrics.json').write_text(json.dumps(semantic_results,indent=2)+'\n')
 np.savez_compressed(out/'pooled_observations.npz',**{key.replace('|','__')+'___'+name:np.concatenate(v)
    for key,d in pools.items() for name,v in d.items()})
 summaries={}
 for key,d in pools.items():
  arrays={n:np.concatenate(v) for n,v in d.items()}
  item={n:distribution(v) for n,v in arrays.items()}
  sd=cal['stick_speed_sd']
  for n in ('stick_vx_m_s','stick_vz_m_s'):
   v=arrays[n];item[n]['gaussian_KS']={'statistic':float(stats.kstest(v,'norm',args=(0,sd)).statistic),'reference_sd':sd}
  v=arrays['stick_speed_m_s'];item['stick_speed_m_s']['rayleigh_KS']={'statistic':float(stats.kstest(v,'rayleigh',args=(0,sd)).statistic),'reference_scale':sd}
  summaries[key]=item
 (out/'pooled_distributions.json').write_text(json.dumps(summaries,indent=2)+'\n')
 manifest={'checkpoint':a.checkpoint,'checkpoint_sha256':T.sha(a.checkpoint),'coefficient':a.coefficient,'device':torch.cuda.get_device_name(device),
  'protocol':'Original transfer panel, seeds, recorded posterior conditions, MAR18 DDPM50 temperature1; teacher CFG1 and text CFG1/4.5',
  'reference_tolerances':cal,'n_records':records,'timesteps':T.TS,'baseline':'research/physical-likelihood-transfer/per_motion_results.jsonl',
  'note':'Pooled distribution goodness-of-fit statistics are descriptive; frames are dependent.'}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
