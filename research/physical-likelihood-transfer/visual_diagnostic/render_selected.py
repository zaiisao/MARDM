#!/usr/bin/env python3
"""Reproduce selected CFG 1/4.5 text-prior examples and render paired comparisons."""
import argparse, hashlib, importlib.util, json, math, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
PANEL=ROOT/'research/historical-physical-evaluation/dev_panel_256.json'
SELECTED_PANEL=ROOT/'research/physical-likelihood-transfer/selected_panel.json'
TRANSFER=ROOT/'research/physical-likelihood-transfer/per_motion_results.jsonl'
REF=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
EM=Path('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_mean.npy')
ES=EM.with_name('eval_std.npy')
FPS=20.
EDGES=[(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(9,10),(9,11),(9,12),(12,13),(12,14),(12,15),(13,16),(14,17),(16,18),(17,19),(18,20),(19,21)]
STATE_NAMES=('Airborne','Flat stick','Flat slide','Forefoot stick','Forefoot slide','Toe-tip stick','Toe-tip slide')
STATE_COLORS=('#7f8790','#20834a','#d1495b','#2878b5','#ef8a24','#8052a5','#d34ab7')
LABELS=('A P0 CFG 1','B J3 CFG 1','C P0 CFG 4.5','D J3 CFG 4.5','E Recorded')

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def helper_module():
 p=ROOT/'research/physical-likelihood-transfer/run_transfer_diagnostic.py'
 spec=importlib.util.spec_from_file_location('transfer_helpers',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
def select_examples():
 records=[json.loads(s) for s in TRANSFER.read_text().splitlines()]
 by={}
 for r in records:
  if r['source']!='full_MAR_generation' or r['condition_mode']!='text_prior' or r['calibration']!='J3_common' or r['CFG']!=1.0:continue
  by.setdefault((r['panel_index'],r['generator_checkpoint']),[]).append(r)
 candidates={}
 for (pid,model),rr in by.items():
  r=rr[0]; candidates.setdefault(pid,{'panel_index':pid,'motion_id':r['motion_id'],'category':r['category'],'frames':r['n_valid_frames']})[model]={
   'nll_per_valid_observation':float(np.mean([x['nll_per_valid_observation_nats']['total'] for x in rr])),
   'quadratic_energy_per_valid_observation':float(np.mean([sum(x['quadratic_per_valid_observation'].values()) for x in rr]))}
 for pid,c in candidates.items():
  c['improvement_P0_minus_J3']=c['P0']['nll_per_valid_observation']-c['J3']['nll_per_valid_observation']
 selection=[]
 for pid in (39,167):
  r=dict(candidates[pid]);r['selection_reason']='required stationary case';selection.append(r)
 for cat in ('walking','running','dancing','jumping','deliberate_foot_lift'):
  pool=[dict(x) for x in candidates.values() if x['category']==cat]
  best=max(pool,key=lambda x:(x['improvement_P0_minus_J3'],-x['panel_index']));best['selection_reason']='largest paired-seed mean P0−J3 physical NLL improvement at text-prior CFG 1 within category';selection.append(best)
  rest=[x for x in pool if x['panel_index']!=best['panel_index']]
  poor=max(rest,key=lambda x:(x['J3']['quadratic_energy_per_valid_observation'],-x['panel_index']));poor['selection_reason']='largest absolute J3 quadratic physical residual energy per valid observation at text-prior CFG 1 among remaining category motions';selection.append(poor)
 selection.sort(key=lambda x:x['panel_index'])
 assert len(selection)==12 and len({x['panel_index'] for x in selection})==12
 return selection

def infer_one(mod,posterior,norm,length,ge,text_embedding,mean,std,device,panel_index):
 from models.foot_contact.inference import recover_world_joints,feet_from_world_joints,posterior_contact_marginals
 from models.foot_contact.geometry import support_point_positions
 joints=recover_world_joints(torch.as_tensor(norm[:length],device=device)[None],torch.tensor([length],device=device),mean,std)[0]
 ankles,toes,sides_t=feet_from_world_joints(joints[None]);ankles=ankles[0];toes=toes[0]
 ankle=ankles.reshape(2,length,3);toe=toes.reshape(2,length,3);sides=torch.arange(2,device=device);lens=torch.full((2,),length,device=device,dtype=torch.long)
 if ge is None:
  with torch.no_grad():geom,_=posterior.geometry_encoder(ankle,toe,lens,sides)
 else:geom=ge.reshape(2,6)
 text=text_embedding
 gamma,_=posterior_contact_marginals(posterior,ankle,toe,geom,lens,text.repeat_interleave(2,0),sides)
 pts=support_point_positions(ankle,toe,geom).detach().cpu().numpy()
 j=joints.detach().cpu().numpy();probs=gamma.detach().cpu().numpy()
 return {'joints':j,'points':pts,'probs':probs,'geometry':geom.detach().cpu().numpy()}

def calc_quantities(points,probs,states,length):
 maps=probs.argmax(-1);conf=probs.max(-1);grounded=1-probs[...,0]
 def ix(s):return np.where(s>=5,2,1)
 def calc_for(st):
  ids=ix(st);out=np.zeros((2,length,3),np.float32)
  for foot in range(2):out[foot]=points[foot,np.arange(length),ids[foot]]
  v=np.zeros((2,length,2),np.float32)
  if length>1:v[:,1:]=np.diff(out[:,:,(0,2)],axis=1)*FPS
  return out,v,np.linalg.norm(v,axis=-1)*100
 pp,pv,ps=calc_for(maps)
 if states is not None:cp,cv,cs=calc_for(states)
 else:cp,cv,cs=pp,pv,ps
 return {'map':maps,'confidence':conf,'grounded':grounded,'plan_point':cp,'plan_velocity':cv,'plan_speed':cs,'map_point':pp,'map_velocity':pv,'map_speed':ps}

def project(x):return np.stack((x[...,0]-.30*x[...,2],x[...,1]+.30*x[...,2]),axis=-1)

def render_video(item,analysis,outpath):
 length=item['frames'];keys=('A','B','C','D','E')
 allj=np.concatenate([analysis[k]['joints'][:length] for k in keys],0);pj=project(allj)
 lo=pj.min((0,1))-np.array([.15,.06]);hi=pj.max((0,1))+np.array([.15,.07])
 support=np.concatenate([analysis[k]['points'][:,:,:length] for k in keys],axis=1)
 feet_xy=support[..., (0,1)]
 flo=feet_xy.reshape(-1,2).min(0)-np.array([.04,.025]);fhi=feet_xy.reshape(-1,2).max(0)+np.array([.04,.035])
 fig=plt.figure(figsize=(10.8,19.2),dpi=100)
 gs=fig.add_gridspec(7,2,height_ratios=[1,1,1,1,1,.34,.34],hspace=.32,wspace=.16)
 bodyaxes=[fig.add_subplot(gs[k,0]) for k in range(5)];feetaxes=[fig.add_subplot(gs[k,1]) for k in range(5)]
 time=np.arange(length)/FPS;timeline=[]
 for ai,k in enumerate(keys):
  j=analysis[k]['joints'][:length];p=analysis[k]['points'][:,:,:length];q=project(j);ax=bodyaxes[ai]
  ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal');ax.grid(alpha=.16)
  xx=np.concatenate([z[:,0] for z in allj]);zz=np.concatenate([z[:,2] for z in allj]);xlo,xhi=np.percentile(xx,[1,99]);zlo,zhi=np.percentile(zz,[1,99])
  for gx in np.linspace(xlo,xhi,6):
   gp=project(np.array([[gx,0.,zlo],[gx,0.,zhi]]));ax.plot(gp[:,0],gp[:,1],color='#bdbdbd',lw=.5,zorder=0)
  for gz in np.linspace(zlo,zhi,6):
   gp=project(np.array([[xlo,0.,gz],[xhi,0.,gz]]));ax.plot(gp[:,0],gp[:,1],color='#bdbdbd',lw=.5,zorder=0)
  ax.set_title(LABELS[ai],fontsize=13,fontweight='bold');ax.set_xticks([]);ax.set_ylabel('Projected height/depth',fontsize=8)
  lines=[ax.plot([],[],color=('#3977ad','#20834a','#c14953','#8052a5','#333333')[ai],lw=2)[0] for _ in EDGES]
  body=ax.scatter([],[],s=10,c=('#3977ad','#20834a','#c14953','#8052a5','#333333')[ai],zorder=4)
  fx=feetaxes[ai];fx.set_xlim(flo[0],fhi[0]);fx.set_ylim(flo[1],fhi[1]);fx.set_aspect('equal');fx.grid(alpha=.15);fx.axhline(0,color='#333333',lw=1.5)
  fx.set_title('Feet, world x vs height • ground y=0',fontsize=10);fx.set_xlabel('World x (m)',fontsize=8);fx.tick_params(labelsize=7)
  text=fx.text(.02,.98,'',transform=fx.transAxes,va='top',ha='left',fontsize=8.0,family='monospace',bbox=dict(facecolor='white',alpha=.9,edgecolor='#cccccc',pad=2))
  tracelines=[[fx.plot([],[],lw=1.2,alpha=.75)[0] for _ in range(3)] for _ in range(2)]
  dots=[fx.scatter([],[],s=38,edgecolors='white',linewidths=.7,zorder=5) for _ in range(6)]
  rings=[fx.scatter([],[],s=95,facecolors='none',edgecolors='black',linewidths=1.2,zorder=6) for _ in range(2)]
  analysis[k]['artists']=(lines,body,text,tracelines,dots,rings)
 for foot in range(2):
  ax=fig.add_subplot(gs[5+foot,:]);ax.set_xlim(0,max(time[-1],.05));ax.set_ylim(4.8,-.7);ax.set_yticks(range(5));ax.set_yticklabels(('A P0/1','B J3/1','C P0/4.5','D J3/4.5','E record'),fontsize=8);ax.grid(axis='x',alpha=.18);ax.set_xlabel(('Left foot' if foot==0 else 'Right foot')+' • state color = J3 MAP; hollow square = prescribed state',fontsize=8)
  for ai,k in enumerate(keys):
   q=analysis[k]['probs'][foot,:length];maps=q.argmax(-1);y=np.full(length,ai,float)
   ax.scatter(time,y,c=[STATE_COLORS[int(s)] for s in maps],s=9,marker='o',linewidths=0)
   state=analysis[k]['states']
   if state is not None:ax.scatter(time,y+.18,facecolors='none',edgecolors=[STATE_COLORS[int(s)] for s in state[foot,:length]],s=13,marker='s',linewidths=.55)
  cursor=ax.axvline(0,color='black',lw=1.5,zorder=9);timeline.append(cursor)
 fig.suptitle(f"{item['motion_id']} • panel {item['panel_index']} • {item['category']} • {item['caption']}\nSynchronized text-prior generation (A–D), recorded motion (E), 20 fps",fontsize=12,fontweight='bold')
 handles=[plt.Line2D([0],[0],marker='o',color='none',markerfacecolor=STATE_COLORS[i],markeredgecolor=STATE_COLORS[i],markersize=7,label=f'{i} {STATE_NAMES[i]}') for i in range(7)]
 fig.legend(handles=handles,ncol=4,loc='lower center',bbox_to_anchor=(.5,.038),frameon=False,fontsize=8)
 fig.text(.5,.005,'Filled circles = J3 MAP; outlined squares = prescribed state. Red overlay flags sticking speed >5 cm/s (illustrative).',ha='center',fontsize=8)
 fig.tight_layout(rect=(0,.08,1,.95))
 writer=FFMpegWriter(fps=20,codec='libx264',bitrate=3200,extra_args=['-pix_fmt','yuv420p'])
 with writer.saving(fig,str(outpath),dpi=100):
  for t in range(length):
   for ai,k in enumerate(keys):
    a=analysis[k];j=a['joints'];p=a['points'];q=a['probs'];st=a['states'];maps=q.argmax(-1);quant=a['quant'];lines,body,txt,traces,dots,rings=a['artists']
    xy=project(j[t]);
    for li,(u,v) in enumerate(EDGES):lines[li].set_data(xy[[u,v],0],xy[[u,v],1])
    body.set_offsets(xy)
    descriptions=[];has_warning=False
    for foot,name in ((0,'L'),(1,'R')):
     m=int(maps[foot,t]);pc=float(q[foot,t,m].max());ground=float(1-q[foot,t,0]);pres=None if st is None else int(st[foot,t]);
     ms=float(quant['map_speed'][foot,t]);mh=float(quant['map_point'][foot,t,1]*1000)
     if pres is None:cs=ms;ch=mh;warn=False;pc_text='—'
     else:
      cs=float(quant['plan_speed'][foot,t]);ch=float(quant['plan_point'][foot,t,1]*1000);pc_text=str(pres)
      persistent=t>0 and pres in (1,3,5) and int(st[foot,t-1])==pres
      warn=bool(persistent and cs>5.)
     if pres is None:
      descriptions.append(f'{name} plan— MAP{m} p{pc:.2f} g{ground:.2f}')
      descriptions.append(f'v{ms:.1f}cm/s h{mh:.0f}mm')
     else:
      descriptions.append(f'{name} P{pres} M{m} p{pc:.2f} g{ground:.2f}')
      prefix='!' if warn else ''
      descriptions.append(f'{prefix}v{cs:.1f}/{ms:.1f}cm/s h{ch:.0f}/{mh:.0f}mm')
      has_warning=has_warning or warn
     start=max(0,t-int(FPS))
     for li in range(3):
      xytrail=np.stack((p[foot,start:t+1,li,0],p[foot,start:t+1,li,1]),-1);traces[foot][li].set_data(xytrail[:,0],xytrail[:,1]);traces[foot][li].set_color(STATE_COLORS[m])
      dots[foot*3+li].set_offsets(p[foot,t,li,(0,1)][None]);dots[foot*3+li].set_color(STATE_COLORS[m])
     pi=int(2 if m>=5 else 1);rings[foot].set_offsets(p[foot,t,pi,(0,1)][None])
    txt.set_text('\n'.join(descriptions));txt.set_color('#b00020' if has_warning else '#222222')
   for c in timeline:c.set_xdata([time[t],time[t]])
   fig.suptitle(f"{item['motion_id']} • panel {item['panel_index']} • {item['category']} • frame {t+1}/{length} • 20 fps",fontsize=12,fontweight='bold')
   writer.grab_frame()
 plt.close(fig)

def render_existing():
 manifest=json.loads((OUT/'selected_examples.json').read_text());z=np.load(OUT/'selected_comparison_arrays.npz',allow_pickle=False)
 ids=[int(x) for x in z['panel_indices']];assert ids==[int(x['panel_index']) for x in manifest['examples']]
 for i,item in enumerate(manifest['examples']):
  n=int(z['lengths'][i]);states=z['conditioning_states'][i,:,:n].astype(np.int64);analysis={}
  for a,key in enumerate(('A','B','C','D','E')):
   q=z['posterior_probabilities'][i,a,:,:n];cond=states if a<4 else None
   points=z['support_points'][i,a,:,:n];analysis[key]={'joints':z['world_joints'][i,a,:n],'points':points,'probs':q,'states':cond,'quant':calc_quantities(points,q,cond,n)}
  render_video(item,analysis,OUT/f'panel_{item["panel_index"]:03d}_{item["motion_id"]}_comparison.mp4')
  print('rerendered',item['panel_index'],item['motion_id'],flush=True)
 manifest['videos_sha256']={p.name:sha(p) for p in OUT.glob('panel_*_comparison.mp4')}
 (OUT/'selected_examples.json').write_text(json.dumps(manifest,indent=2)+'\n')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--render-existing',action='store_true');args=ap.parse_args();device=torch.device(args.device)
 if args.render_existing:render_existing();return
 if device.type!='cuda' or not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.cuda.set_device(device);torch.set_num_threads(4);mod=helper_module();panel=json.loads(PANEL.read_text())['items'];selected=select_examples();base_selection=json.loads(SELECTED_PANEL.read_text())['motions'];srows={int(x['panel_index']):panel[int(x['panel_index'])] for x in base_selection};selected_ids={x['panel_index'] for x in selected}
 rows=list(srows.values());rows.sort(key=lambda r:int(r['panel_index']));refz=np.load(REF,allow_pickle=False);ref=refz['normalized_motions'].astype(np.float32)
 em=torch.as_tensor(np.load(EM).astype(np.float32),device=device);es=torch.as_tensor(np.load(ES).astype(np.float32),device=device)
 mean=torch.as_tensor(np.load(mod.DATA/'Mean.npy').astype(np.float32),device=device);std=torch.as_tensor(np.load(mod.DATA/'Std.npy').astype(np.float32),device=device)
 gman=json.loads(mod.GMAN.read_text());posterior,_,_=mod.load_posterior(Path(gman['j3_checkpoint']),Path(gman['corrected_p3_checkpoint']),device)
 ae=mod.AE_models['AE_Model'](input_width=67).to(device).eval();aeblob=torch.load(gman['autoencoder'],map_location='cpu',weights_only=False);ae.load_state_dict(aeblob['ae'],strict=True);ae.requires_grad_(False)
 models={v:mod.model_for(v,Path(gman['generator_checkpoint']),Path(gman['j3_checkpoint']),device) for v in ('P0_ema','J3_ema')}
 cache_path=OUT/'selected_generation_cache.npz';generated={};conds={}
 if cache_path.exists():
  z=np.load(cache_path,allow_pickle=False)
  for ii,item in enumerate(selected):
   pid=item['panel_index'];nn=int(item['frames']);conds[pid]={'text_geometry':torch.as_tensor(z['geometry'][ii:ii+1],device=device),'text_states':torch.as_tensor(z['states'][ii:ii+1],device=device,dtype=torch.long)}
   generated[pid]={key:z['motions'][ii,aa,:nn].copy() for aa,key in enumerate((('P0',1.),('J3',1.),('P0',4.5),('J3',4.5)))}
  print('reusing cached selected generations and text-prior conditions',flush=True)
 else:
  ae=mod.AE_models['AE_Model'](input_width=67).to(device).eval();aeblob=torch.load(gman['autoencoder'],map_location='cpu',weights_only=False);ae.load_state_dict(aeblob['ae'],strict=True);ae.requires_grad_(False)
  conds=mod.sample_conditions(rows,ref,posterior,models['J3_ema'],em,es,device)
  by={}
  for r in rows:by.setdefault(int(r['panel_index'])//8,[]).append(r)
  for gi,rs0 in sorted(by.items()):
   targets=[int(r['panel_index']) for r in rs0 if int(r['panel_index']) in selected_ids]
   if not targets:continue
   rs=sorted(rs0,key=lambda r:len(r['tokens'])+2,reverse=True);ml=max(int(r['frames']) for r in rs)//4
   seed=int(panel[gi*8]['paired_generation_seed']);gp=torch.Generator(device=device).manual_seed(seed+88_013);priorities=torch.rand((len(rs),ml),generator=gp,device=device)
   for variant in ('P0_ema','J3_ema'):
    for cfg in (1.,4.5):
     pred=mod.gen_batch(models[variant],rs,conds,'text',cfg,seed,priorities,device,ae,mean,std,em,es)
     for i,r in enumerate(rs):
      pid=int(r['panel_index'])
      if pid in selected_ids:generated.setdefault(pid,{})[(variant.split('_')[0],cfg)]=pred[i,:int(r['frames'])]
   print('render batch',gi,'targets',targets,flush=True)
  mc=np.zeros((12,4,196,67),np.float32);gc=np.zeros((12,12),np.float32);sc=np.zeros((12,2,196),np.int8);lc=[]
  for ii,item in enumerate(selected):
   pid=item['panel_index'];nn=int(item['frames']);lc.append(nn);gc[ii]=conds[pid]['text_geometry'].detach().cpu().numpy().reshape(-1);sc[ii,:,:nn]=conds[pid]['text_states'][0,:,:nn].cpu().numpy().astype(np.int8)
   for aa,key in enumerate((('P0',1.),('J3',1.),('P0',4.5),('J3',4.5))):mc[ii,aa,:nn]=generated[pid][key]
  np.savez_compressed(cache_path,motions=mc,geometry=gc,states=sc,lengths=np.asarray(lc,np.int32),panel_indices=np.asarray([x['panel_index'] for x in selected]))
 results=[];recorded={};
 for it in selected:
  pid=it['panel_index'];r=panel[pid];n=int(r['frames']);geom=conds[pid]['text_geometry'].to(device);states=conds[pid]['text_states'][0,:,:n].cpu().numpy().astype(np.int64)
  caption=r['caption'];text=models['J3_ema'].encode_text([caption])
  outputs={};states_by={}
  for tag,key in zip(('A','B','C','D'),(('P0',1.),('J3',1.),('P0',4.5),('J3',4.5))):
   norm=generated[pid][key];ana=infer_one(mod,posterior,norm,n,geom,text,mean,std,device,pid);q=ana['probs'];quant=calc_quantities(ana['points'],q,states,n);outputs[tag]={**ana,'quant':quant,'states':states.copy()}
  rv=ref[pid,:n];rtext=models['J3_ema'].encode_text([caption])
  rec=infer_one(mod,posterior,rv,n,None,rtext,mean,std,device,pid);quant=calc_quantities(rec['points'],rec['probs'],None,n);outputs['E']={**rec,'quant':quant,'states':None};recorded[pid]=rv
  for tag in outputs:results.append((pid,tag,outputs[tag]))
  it['frames']=n;it['caption']=caption;it['visual_seed']=int(panel[(pid//8)*8]['paired_generation_seed']);it['geometry']=geom.detach().cpu().numpy().reshape(-1).tolist();it['contact_state_occupancy']={str(s):float((states==s).mean()) for s in range(7)}
  render_video(it,outputs,OUT/f'panel_{pid:03d}_{it["motion_id"]}_comparison.mp4');it['video']=f'panel_{pid:03d}_{it["motion_id"]}_comparison.mp4';print('video complete',pid,it['motion_id'],flush=True)
 # Save arrays needed to regenerate the renderer and validate annotation provenance.
 motion_arr=np.zeros((12,5,196,67),np.float32);prob=np.zeros((12,5,2,196,7),np.float32);states_arr=np.full((12,2,196),-1,np.int8);point=np.zeros((12,5,2,196,3,3),np.float32);joints=np.zeros((12,5,196,22,3),np.float32);lengths=[]
 for i,it in enumerate(selected):
  n=it['frames'];lengths.append(n);pid=it['panel_index'];r=panel[pid]
  for a,tag in enumerate(('A','B','C','D','E')):
   obj=next(x for p,t,x in results if p==pid and t==tag);motion_arr[i,a,:n]=generated[pid][(('P0',1.),('J3',1.),('P0',4.5),('J3',4.5))[a]] if a<4 else recorded[pid]
   prob[i,a,:,:n]=obj['probs'];point[i,a,:,:n]=obj['points'];joints[i,a,:n]=obj['joints']
  states_arr[i,:,:n]=conds[pid]['text_states'][0,:,:n].cpu().numpy().astype(np.int8)
 np.savez_compressed(OUT/'selected_comparison_arrays.npz',normalized_motions=motion_arr,posterior_probabilities=prob,conditioning_states=states_arr,support_points=point,world_joints=joints,lengths=np.asarray(lengths,np.int32),panel_indices=np.asarray([x['panel_index'] for x in selected]))
 # Selection metadata, provenance, and checksums.
 manifest={'selection_method':'From saved 64-motion text-prior CFG1 results. One per stationary required case. Each nonstationary category: maximum P0−J3 mean NLL gain, and among remaining examples maximum J3 quadratic residual energy per valid observation. Seed slot 0 rendered.','examples':selected,'conditions':list(LABELS),'generation':{'source':'text-conditioned J3 learned geometry/contact prior sampled once per selected motion','MAR':18,'reverse_diffusion':'DDPM50','CFG':[1.,4.5],'temperature':1.,'visual_seed_slot':0,'batching':'same selected 64-panel subset groups and descending text-token-length order as transfer run','paired_randomness':'same priorities and seed reset across P0/J3 and CFG; same single geometry/contact plan across A-D'},'recorded_reference':{'path':str(REF),'sha256':sha(REF),'array':'normalized_motions','provenance':'independent validation_reference_panel_256.npz, not archived generated output'},'checkpoint_manifest':str(mod.GMAN),'checkpoints':{'P0':gman['generator_checkpoint'],'P0_sha256':gman['generator_checkpoint_sha256'],'J3':gman['j3_checkpoint'],'J3_sha256':gman['j3_checkpoint_sha256'],'P3':gman['corrected_p3_checkpoint'],'P3_sha256':gman['corrected_p3_checkpoint_sha256'],'AE':gman['autoencoder'],'AE_sha256':gman['autoencoder_sha256']},'posterior_inference':'fixed sampled text-prior geometry for generated samples; geometry-encoder mean for recorded motion; exact J3 contact posterior marginals','state_color_key':{str(i):{'name':STATE_NAMES[i],'hex':STATE_COLORS[i]} for i in range(7)},'sticking_warning_cm_s':5.0,'warning_note':'Illustrative visualization threshold, not a formal acceptance criterion','device':torch.cuda.get_device_name(device),'inputs':{'panel_sha256':sha(PANEL),'selected_panel_sha256':sha(SELECTED_PANEL),'transfer_per_motion_sha256':sha(TRANSFER)},'arrays_sha256':None}
 manifest['arrays_sha256']=sha(OUT/'selected_comparison_arrays.npz');manifest['videos_sha256']={p.name:sha(p) for p in OUT.glob('panel_*_comparison.mp4')}
 (OUT/'selected_examples.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('DONE',len(selected),'videos',flush=True)
if __name__=='__main__':main()
