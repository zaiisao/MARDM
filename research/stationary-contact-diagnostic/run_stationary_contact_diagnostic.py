#!/usr/bin/env python3
"""Paired stationary-motion contact-plan diagnostic for Verified J3 EMA."""
import argparse, hashlib, importlib.util, json, random, sys, textwrap, zipfile
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.chain import chain_marginals
from models.foot_contact.geometry import load_support_geometry,support_point_positions
from models.foot_contact.inference import feet_from_world_joints,posterior_contact_marginals,sample_text_geometry_and_states
from models.foot_contact.posterior import ManuscriptContactPosterior
from train_physmard import load_generator
from utils.motion_process import recover_from_ric

MANIFEST=ROOT/'research/verified-physmard/results/evaluation/generation_manifests/Verified_J3_EMA.json'
PANEL=ROOT/'research/historical-physical-evaluation/dev_panel_256.json'
ARCHIVED=Path('/disk4/jaehoon/physmard_verified_20261217/generated/Verified_J3_EMA/generated_dev_panel_256.npz')
DATA=Path('/disk4/jaehoon/HumanML3D')
BASE=Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')
TARGETS=((39,'001212','ab_03'),(167,'M010213','ab_09'))
ARMS=('A_original_prior','B_flat_sticking','C_flat_sliding')
ARM_LABELS=('A  Original sampled plan','B  Flat sticking (state 1)','C  Flat sliding (state 2)','D  Archived A replay (re-encoded geometry)')
FPS=20.0
EDGES=[(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(9,10),(9,11),(9,12),(12,13),(12,14),(12,15),(13,16),(14,17),(16,18),(17,19),(18,20),(19,21)]
STATE_NAMES=('Airborne','Flat stick','Flat slide','Forefoot stick','Forefoot slide','Toe-tip stick','Toe-tip slide')
STATE_COLORS=('#7f8790','#20834a','#d1495b','#2878b5','#ef8a24','#8052a5','#d34ab7')

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def capture_rng():
    # First operation after sample_text_geometry_and_states returns.
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch_cpu':torch.get_rng_state().clone(),
            'torch_cuda_all':[x.clone() for x in torch.cuda.get_rng_state_all()]}

def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch_cpu']);torch.cuda.set_rng_state_all(s['torch_cuda_all'])

def eval_normalize(x,mean,std,eval_mean,eval_std):
    return ((x*std[None,None]+mean[None,None]-eval_mean[None,None])/eval_std[None,None]).float()

def prior_probabilities(posterior,text,geometry,frame_lengths,padded_frames):
    b=len(text);ft=text.repeat_interleave(2,dim=0);g=geometry.reshape(b*2,6)
    sides=torch.arange(2,device=text.device).repeat(b);lengths=frame_lengths[:,None].expand(-1,2).reshape(-1)
    init,edge=posterior.contact_prior(ft,g,sides,padded_frames)
    gamma,_=chain_marginals(init,edge.new_zeros((b*2,padded_frames,7)),edge,lengths)
    return gamma.reshape(b,2,padded_frames,7)

def batch_generate(model,ae,posterior,batch_rows,eval_mean,eval_std,train_mean,train_std,device,archived):
    ordered=sorted(batch_rows,key=lambda r:len(r['tokens'])+2,reverse=True)
    ids=[int(r['panel_index']) for r in ordered];target_info=next(t for t in TARGETS if t[0] in ids)
    panel_i,motion_id,label=target_info;pos=ids.index(panel_i)
    frames=torch.tensor([int(r['frames']) for r in ordered],device=device,dtype=torch.long)
    latent_lengths=frames//4;seed=int(ordered[0]['paired_generation_seed']);sampled={}
    class Sampler:
        @torch.no_grad()
        def __call__(self,text,m_lens,padded_frames):
            result=sample_text_geometry_and_states(posterior,posterior.contact_prior,text,
                torch.as_tensor(m_lens,device=device,dtype=torch.long)*4,padded_frames)
            sampled['geometry'],sampled['states']=result
            sampled['rng_after_contact_sampling']=capture_rng()
            sampled['padded_frames']=int(padded_frames)
            return result
    captions=[r['caption'] for r in ordered];seed_all(seed)
    with torch.inference_mode():
        z=model.generate(captions,latent_lengths,timesteps=18,cond_scale=4.5,temperature=1.0,contact_sampler=Sampler())
        decoded=model.decoder_time_major(ae.decode_for_valid_lengths(z,latent_lengths)).float()
        a=eval_normalize(decoded,train_mean,train_std,eval_mean,eval_std).cpu().numpy()
        geom=sampled['geometry'].clone();states=sampled['states'].clone();rng=sampled['rng_after_contact_sampling']
        probs=prior_probabilities(posterior,model.encode_text(captions),geom,frames,int(sampled['padded_frames']))
        outputs={'A_original_prior':a}
        for arm,val in (('B_flat_sticking',1),('C_flat_sliding',2)):
            changed=states.clone();changed[pos,:,:int(frames[pos])]=val
            restore_rng(rng)
            z=model.generate(captions,latent_lengths,timesteps=18,cond_scale=4.5,temperature=1.0,
                geometry=geom.clone(),contact_states=changed)
            decoded=model.decoder_time_major(ae.decode_for_valid_lengths(z,latent_lengths)).float()
            outputs[arm]=eval_normalize(decoded,train_mean,train_std,eval_mean,eval_std).cpu().numpy()
    n=int(frames[pos]);arch=archived['normalized_motions'][panel_i,:n];rep=outputs['A_original_prior'][pos,:n]
    reproduction={'panel_index':panel_i,'motion_id':motion_id,'batch_seed':seed,'target_length_frames':n,
        'mean_abs_difference':float(np.abs(rep-arch).mean()),'max_abs_difference':float(np.abs(rep-arch).max()),
        'within_1e-5':bool(np.allclose(rep,arch,atol=1e-5,rtol=1e-5))}
    companions={}
    for arm in ('B_flat_sticking','C_flat_sliding'):
        diffs=[float(np.abs(outputs[arm][q,:int(frames[q])]-a[q,:int(frames[q])]).max()) for q in range(len(ids)) if q!=pos]
        companions[arm]={'other_batch_samples':len(diffs),'max_abs_motion_difference':max(diffs,default=0.),'allclose_1e-5':all(x<=1e-5 for x in diffs)}
    return {'case_label':label,'panel_index':panel_i,'motion_id':motion_id,'target_position_in_sorted_batch':pos,
        'batch_panel_indices_sorted':ids,'batch_seed':seed,'captured_rng':rng,'sampled_geometry':geom[pos].cpu().numpy(),
        'sampled_states':states[pos,:,:n].cpu().numpy(),'sampled_prior_probs':probs[pos,:,:n].cpu().numpy(),
        'reproduction':reproduction,'companion_invariance':companions,
        'conditioned_eval_motions':{arm:outputs[arm][pos].copy() for arm in ARMS},
        'sampled_batch_states':states.cpu(),'sampled_batch_geometry':geom.cpu(),'sampled_batch_prior_probs':probs.cpu(),
        'lengths':frames.cpu().numpy(),'ordered_rows':ordered}

def load_models(manifest,device):
    for file_key,hash_key in (('autoencoder','autoencoder_sha256'),('generator_checkpoint','generator_checkpoint_sha256'),
        ('j3_checkpoint','j3_checkpoint_sha256'),('corrected_p3_checkpoint','corrected_p3_checkpoint_sha256')):
        if sha256(manifest[file_key])!=manifest[hash_key]:raise ValueError(f'{file_key} hash mismatch')
    ae=AE_models['AE_Model'](input_width=67).to(device).eval();blob=torch.load(manifest['autoencoder'],map_location='cpu',weights_only=False)
    ae.load_state_dict(blob['ae'],strict=True);ae.requires_grad_(False);del blob
    model=physmard_manuscript(ae_dim=512,cond_mode='text',prediction='xstart',use_kl=False,
        contact_conditioning=True,contact_attention_mode='aligned_local').to(device)
    load_generator(model,BASE,Path(manifest['generator_checkpoint']))
    saved=torch.load(manifest['j3_checkpoint'],map_location='cpu',weights_only=False)
    model.load_state_dict(saved['ema_contact'],strict=False);ps=saved['posterior'];anatomy=load_support_geometry();side_names=('left','right')
    posterior=ManuscriptContactPosterior(ps['geometry_encoder.feature_mean'],ps['geometry_encoder.feature_sd'],
        torch.tensor([anatomy[s]['mean'] for s in side_names]),torch.tensor([anatomy[s]['covariance'] for s in side_names]))
    posterior.load_state_dict(ps,strict=True);posterior.to(device).eval().requires_grad_(False)
    model.eval().requires_grad_(False)
    return model,ae,posterior,saved

def load_b6_ui(device):
    endpoint=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
    fatcat=Path('/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f')
    teacher=Path('/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance')
    ui_path=Path('/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
    b6_path=Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
    sys.path.insert(0,str(endpoint));sys.path.extend((str(fatcat),str(teacher)))
    from original_raw_B6_source.inference import load_model
    spec=importlib.util.spec_from_file_location('stationary_b6_ui',ui_path)
    ui=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ui;spec.loader.exec_module(ui)
    b6=load_model(str(device),checkpoint=str(b6_path)).eval().requires_grad_(False)
    return ui,b6,b6_path

def load_recorded_reference_motion(data_root,target,eval_mean,eval_std,generated_a=None):
    motion_id=str(target['motion_id'])
    crop_start=int(target['reference_crop_start'])
    length=int(target['frames'])
    path=Path(data_root)/'new_joint_vecs'/f'{motion_id}.npy'
    raw=np.load(path,allow_pickle=False)
    if crop_start<0 or crop_start+length>raw.shape[0]:
        raise ValueError(f'Invalid crop [{crop_start}:{crop_start+length}] for {motion_id} with shape {raw.shape}')
    cropped=raw[crop_start:crop_start+length,:67].astype(np.float32)
    ref=((cropped-eval_mean[:67][None])/eval_std[:67][None]).astype(np.float32)
    if not np.all(np.isfinite(ref)):
        raise ValueError(f'Non-finite values in recorded reference {motion_id}')
    if generated_a is not None and np.allclose(ref,generated_a[:length],atol=1e-4,rtol=1e-4):
        raise AssertionError(f'Recorded reference for {motion_id} unexpectedly matches generated A_original_prior')
    return ref

def motion_analysis(norm_motion,length,geometry,text_vector,posterior,ui,b6,eval_mean,eval_std,panel_index,device):
    x=torch.as_tensor(norm_motion[:length],device=device,dtype=torch.float32)[None]
    physical=x*eval_std[None,None]+eval_mean[None,None];joints=recover_from_ric(physical,22)
    ankles,toes,_=feet_from_world_joints(joints);ankle=ankles.reshape(2,length,3);toe=toes.reshape(2,length,3)
    lens=torch.full((2,),length,device=device,dtype=torch.long);sides=torch.arange(2,device=device);textfeet=text_vector.repeat_interleave(2,0)
    if geometry is None:
        with torch.no_grad():g,_=posterior.geometry_encoder(ankle,toe,lens,sides)
    else:g=torch.as_tensor(geometry,device=device,dtype=torch.float32).reshape(2,6)
    gamma,xi=posterior_contact_marginals(posterior,ankle,toe,g,lens,textfeet,sides)
    points=support_point_positions(ankle,toe,g).detach().cpu().numpy()
    joints_np=joints[0].detach().cpu().numpy()
    pot=ui.foot_potentials(b6,joints_np,samples=8,seed=734101+int(panel_index))
    bp=ui.infer(pot,ui.Config(name='stationary_contact_diagnostic',arm='unrestricted'))
    return {'joints':joints_np,'points':points,'j3_probs':gamma.detach().cpu().numpy(),
        'j3_edge_probs':xi.detach().cpu().numpy(),'b6_probs':bp['state'].astype(np.float32),
        'geometry':g.detach().cpu().numpy()}

def run_condition_metrics(condition_state,points,joints):
    # points [foot,T,landmark,xyz]; frame zero velocity is defined as zero.
    horizontal=points[..., (0,2)];vel=np.zeros_like(horizontal)
    if len(points[0])>1:vel[:,1:]=np.diff(horizontal,axis=1)*FPS
    speed=np.linalg.norm(vel,axis=-1);net=horizontal-horizontal[:,:1]
    path=np.zeros((2,len(points[0]),3),np.float32)
    if len(points[0])>1:path[:,1:]=np.cumsum(speed[:,1:]/FPS,axis=1)
    root_vel=np.zeros((len(joints),2),np.float32)
    if len(joints)>1:root_vel[1:]=np.diff(joints[:,0,(0,2)],axis=0)*FPS
    root_speed=np.linalg.norm(root_vel,axis=-1)
    st=np.full((2,len(joints)),-1,dtype=np.int64) if condition_state is None else np.asarray(condition_state,dtype=np.int64)[:,:len(joints)]
    idx=np.where(st>=5,2,1);idx[st==0]=-1
    active_speed=np.full((2,len(joints)),np.nan,np.float32);active_height=np.full_like(active_speed,np.nan);active_net=np.full((2,len(joints),2),np.nan,np.float32)
    for f in range(2):
        for t in range(len(joints)):
            q=idx[f,t]
            if q>=0:active_speed[f,t]=speed[f,t,q];active_height[f,t]=points[f,t,q,1];active_net[f,t]=net[f,t,q]
    stick=np.zeros((2,max(len(joints)-1,0)),bool);slide=np.zeros_like(stick)
    if condition_state is not None and len(joints)>1:
        prev,cur=st[:,:-1],st[:,1:];stick=(prev==cur)&np.isin(cur,(1,3,5));slide=(prev==cur)&np.isin(cur,(2,4,6))
    def segment_stats(mask):
        speeds=[];disps=[];durs=[];paths=[];nseg=0
        for f in range(2):
            t=0
            while t<mask.shape[1]:
                if not mask[f,t]:t+=1;continue
                a=t
                while t<mask.shape[1] and mask[f,t]:t+=1
                b=t; frame_ids=np.arange(a,b+1);point_ids=idx[f,frame_ids]
                if np.any(point_ids<0):continue
                vals=np.asarray([speed[f,q,p] for q,p in zip(frame_ids[1:],point_ids[1:])])
                pos=np.asarray([horizontal[f,q,p] for q,p in zip(frame_ids,point_ids)])
                if len(vals):speeds.extend(vals.tolist());paths.append(float(vals.sum()/FPS))
                if len(pos):disps.append(float(np.linalg.norm(pos[-1]-pos[0])))
                durs.append((b-a)/FPS);nseg+=1
        return {'self_transition_count':int(mask.sum()),'segment_count':nseg,
            'mean_support_speed_cm_s':float(np.mean(speeds)*100) if speeds else None,
            'mean_segment_net_displacement_cm':float(np.mean(disps)*100) if disps else None,
            'mean_segment_duration_s':float(np.mean(durs)) if durs else None,'total_segment_path_cm':float(np.sum(paths)*100) if paths else 0.0}
    local=np.linalg.norm(np.diff(joints[:,1:]-joints[:,:1],axis=0),axis=-1)*FPS if len(joints)>1 else np.zeros((0,21))
    return {'support_horizontal_velocity_m_s':vel,'support_horizontal_speed_m_s':speed,
        'support_cumulative_net_displacement_m':net,'support_cumulative_path_m':path,
        'condition_support_index':idx,'condition_support_speed_m_s':active_speed,
        'condition_support_height_m':active_height,'condition_support_net_displacement_m':active_net,
        'root_velocity_xz_m_s':root_vel,'root_speed_m_s':root_speed,
        'root_travel_m':float(np.linalg.norm(np.diff(joints[:,0,(0,2)],axis=0),axis=-1).sum()) if len(joints)>1 else 0.,
        'root_net_displacement_m':float(np.linalg.norm(joints[-1,0,(0,2)]-joints[0,0,(0,2)])),
        'mean_root_speed_m_s':float(root_speed.mean()),'mean_local_joint_speed_m_s':float(local.mean()) if local.size else 0.,
        'mean_conditioned_support_speed_cm_s':float(np.nanmean(active_speed)*100) if np.isfinite(active_speed).any() else None,
        'conditioned_sticking_intervals':segment_stats(stick),'conditioned_sliding_intervals':segment_stats(slide)}

def frame_rows(case,arm,length,cond,prior,analysis,metrics):
    rows=[];pts=analysis['points'];probs=analysis['j3_probs'].reshape(2,length,7);b6=analysis['b6_probs']
    for foot,name in enumerate(('left','right')):
        for t in range(length):
            state=int(cond[foot,t]) if cond is not None else None;idx=int(metrics['condition_support_index'][foot,t])
            rows.append({'case':case['case_label'],'panel_index':case['panel_index'],'motion_id':case['motion_id'],'condition':arm,'frame':t,'foot':name,
                'conditioning_contact_state':state,'text_prior_state_probabilities':prior[foot,t].tolist() if prior is not None else None,
                'fitted_j3_posterior_probabilities':probs[foot,t].tolist(),'fitted_j3_posterior_map_state':int(probs[foot,t].argmax()),
                'b6_posterior_probabilities':b6[foot,t].tolist(),'b6_posterior_map_state':int(b6[foot,t].argmax()),
                'anatomical_support_point_heights_m':pts[foot,t,:,1].tolist(),
                'support_point_horizontal_velocity_xz_m_s':metrics['support_horizontal_velocity_m_s'][foot,t].tolist(),
                'support_point_horizontal_speed_cm_s':(metrics['support_horizontal_speed_m_s'][foot,t]*100).tolist(),
                'support_point_cumulative_net_displacement_xz_m':metrics['support_cumulative_net_displacement_m'][foot,t].tolist(),
                'support_point_cumulative_path_m':metrics['support_cumulative_path_m'][foot,t].tolist(),
                'condition_support_point_index':idx if idx>=0 else None,
                'condition_support_point_height_m':float(metrics['condition_support_height_m'][foot,t]) if idx>=0 else None,
                'condition_support_speed_cm_s':float(metrics['condition_support_speed_m_s'][foot,t]*100) if idx>=0 else None,
                'condition_support_cumulative_net_displacement_xz_m':metrics['condition_support_net_displacement_m'][foot,t].tolist() if idx>=0 else None,
                'root_velocity_xz_m_s':metrics['root_velocity_xz_m_s'][t].tolist(),'root_speed_m_s':float(metrics['root_speed_m_s'][t])})
    return rows

def project(points):return np.stack((points[...,0]-.35*points[...,2],points[...,1]+.35*points[...,2]),axis=-1)

def render_case(case,out,analysis,metrics,length):
    keys=(*ARMS,'recorded_reference')
    allj=np.concatenate([analysis[k]['joints'] for k in keys],axis=0);bp=project(allj)
    lo=bp.min(axis=(0,1))-np.array([.3,.25]);hi=bp.max(axis=(0,1))+np.array([.3,.25])
    ap=np.concatenate([analysis[k]['points'].transpose(1,0,2,3) for k in keys],axis=0);fp=project(ap)
    flo=fp.min(axis=(0,1,2))-np.array([.18,.15]);fhi=fp.max(axis=(0,1,2))+np.array([.18,.15])
    fig,axes=plt.subplots(5,2,figsize=(12,29),dpi=100,gridspec_kw={'height_ratios':[1,1,1,1,.66]})
    arm_colors=('#3b78b4','#278658','#c14953','#59636e');artists=[];caption=textwrap.fill(case['caption'],width=66)
    def state_text(state):return '—' if state is None or int(state)<0 else f'{int(state)} {STATE_NAMES[int(state)]}'
    def point_index(state):return 1 if state<5 else 2
    for ai,key in enumerate(keys):
        j=analysis[key]['joints'];p=analysis[key]['points'];post=analysis[key]['j3_probs'].reshape(2,length,7)
        cond=case['states_by_arm'].get(key);ax=axes[ai,0]
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal');ax.grid(alpha=.14)
        ax.set_title(ARM_LABELS[ai],fontsize=15,fontweight='bold',loc='left');ax.set_ylabel('Full body • projected height/depth')
        lines=[ax.plot([],[],color=arm_colors[ai],lw=2.3)[0] for _ in EDGES];body=ax.scatter([],[],s=14,c=arm_colors[ai],zorder=4)
        f=axes[ai,1];f.set_xlim(flo[0],fhi[0]);f.set_ylim(flo[1],fhi[1]);f.set_aspect('equal');f.grid(alpha=.15)
        f.set_title('Anatomical support points • inferred state color',fontsize=12);f.set_xlabel('Projected horizontal position');f.set_ylabel('Projected height/depth')
        xlo,xhi=np.percentile(j[...,0],[1,99]);zlo,zhi=np.percentile(j[...,2],[1,99])
        for gx in np.linspace(xlo,xhi,6):
            q=project(np.asarray([[gx,0,zlo],[gx,0,zhi]]));ax.plot(q[:,0],q[:,1],color='#bdbdbd',lw=.6,zorder=0);f.plot(q[:,0],q[:,1],color='#bdbdbd',lw=.6,zorder=0)
        for gz in np.linspace(zlo,zhi,6):
            q=project(np.asarray([[xlo,0,gz],[xhi,0,gz]]));ax.plot(q[:,0],q[:,1],color='#bdbdbd',lw=.6,zorder=0);f.plot(q[:,0],q[:,1],color='#bdbdbd',lw=.6,zorder=0)
        ax.text(.015,.02,'Ground plane y=0',transform=ax.transAxes,fontsize=9,color='#555555')
        traces=[[f.plot([],[],color=STATE_COLORS[0],lw=2.2,alpha=.8)[0] for _ in range(3)] for _ in range(2)]
        point_artists=[f.scatter([],[],s=48,c='#777777',edgecolors='white',linewidths=.7,zorder=5) for _ in range(6)]
        active_rings=[f.scatter([],[],s=100,facecolors='none',edgecolors='black',linewidths=1.3,zorder=6) for _ in range(2)]
        txt=ax.text(.015,.975,'',transform=ax.transAxes,va='top',fontsize=9.3,family='monospace',
            bbox=dict(facecolor='white',alpha=.92,edgecolor='#cccccc',pad=4))
        artists.append((lines,body,traces,point_artists,active_rings,txt))
    # Two synchronized timelines. Filled circles are J3 MAP states and hollow squares are supplied conditions.
    timeline_artists=[];time_axis=np.arange(length)/FPS
    for foot,axis in enumerate(axes[4]):
        axis.set_xlim(0,max(time_axis[-1],.1));axis.set_ylim(3.65,-.65);axis.set_yticks(range(4));axis.set_yticklabels(('A sampled','B sticking','C sliding','Reference'))
        axis.set_xlabel('Time (s)');axis.set_title(('Left foot' if foot==0 else 'Right foot')+' • contact-state timeline',fontsize=12)
        axis.grid(axis='x',alpha=.18);axis.set_xticks(np.arange(0,length/FPS+1e-4,1.0))
        cursor=axis.axvline(0,color='black',lw=1.5,zorder=8)
        for ai,key in enumerate(keys):
            probs=analysis[key]['j3_probs'].reshape(2,length,7)[foot]
            maps=probs.argmax(-1);ys=np.full(length,ai,dtype=float)
            axis.scatter(time_axis,ys,c=[STATE_COLORS[int(s)] for s in maps],s=14,marker='o',linewidths=0,zorder=3)
            cond=case['states_by_arm'].get(key)
            if cond is not None:
                cs=np.asarray(cond)[foot,:length]
                axis.scatter(time_axis,ys+.19,facecolors='none',edgecolors=[STATE_COLORS[int(s)] for s in cs],s=22,marker='s',linewidths=.8,zorder=4)
        axis.set_ylim(3.65,-.65);axis.set_yticks(range(4));axis.set_yticklabels(('A sampled','B sticking','C sliding','Reference'))
        timeline_artists.append(cursor)
    handles=[plt.Line2D([0],[0],marker='o',color='none',markerfacecolor=STATE_COLORS[s],markersize=7,label=f'{s} {STATE_NAMES[s]}') for s in range(7)]
    handles += [plt.Line2D([0],[0],marker='o',color='none',markerfacecolor='#444444',markersize=6,label='J3 MAP'),
        plt.Line2D([0],[0],marker='s',color='#444444',markerfacecolor='none',markersize=6,label='Conditioned state (offset)')]
    fig.legend(handles=handles,ncol=5,loc='lower center',bbox_to_anchor=(.5,.001),frameon=False,fontsize=9)
    title=fig.suptitle(f'{case["motion_id"]} • {caption}\nFrame 1/{length} • 20 fps',fontsize=13,fontweight='bold',y=.997)
    fig.tight_layout(rect=(0,.045,1,.945));path=out/f'{case["case_label"]}_A_B_C_annotated.mp4'
    writer=FFMpegWriter(fps=20,codec='libx264',bitrate=3200,extra_args=['-pix_fmt','yuv420p'])
    with writer.saving(fig,str(path),dpi=100):
        for t in range(length):
            title.set_text(f'{case["motion_id"]} • {caption}\nFrame {t+1}/{length} • 20 fps')
            for ai,key in enumerate(keys):
                j=analysis[key]['joints'];p=analysis[key]['points'];post=analysis[key]['j3_probs'].reshape(2,length,7)
                cond=case['states_by_arm'].get(key);lines,body,traces,point_artists,active_rings,txt=artists[ai]
                q=project(j[t])
                for k,(a,b) in enumerate(EDGES):lines[k].set_data(q[[a,b],0],q[[a,b],1])
                body.set_offsets(q);overlay=[]
                for foot,name in ((0,'L'),(1,'R')):
                    probs=post[foot,t];state=int(probs.argmax());confidence=float(probs[state]);grounded=float(1-probs[0])
                    cstate=None if cond is None else int(cond[foot,t]);idx=point_index(state)
                    velocity=metrics[key]['support_horizontal_velocity_m_s'][foot,t,idx]
                    speed=float(np.linalg.norm(velocity)*100);height=float(p[foot,t,idx,1]*1000)
                    if cstate is None:cond_support_speed=None;warn=False
                    elif cstate in (1,3,5):
                        cidx=point_index(cstate);cond_support_speed=float(np.linalg.norm(metrics[key]['support_horizontal_velocity_m_s'][foot,t,cidx])*100)
                        warn=cond_support_speed>5.0
                    else:cond_support_speed=None;warn=False
                    prefix='⚠ ' if warn else '  '
                    overlay.append(f'{prefix}{name} cond {state_text(cstate)}')
                    overlay.append(f'   J3 {state_text(state)}  conf {confidence:.2f}  grounded {grounded:.2f}')
                    extra=f'   support {speed:5.1f} cm/s  height {height:6.1f} mm'
                    if warn:extra+=f'  STICK >5 ({cond_support_speed:.1f})'
                    overlay.append(extra)
                    start=max(0,t-int(FPS))
                    for landmark in range(3):
                        trace=project(p[foot,start:t+1,landmark]);traces[foot][landmark].set_color(STATE_COLORS[state]);traces[foot][landmark].set_data(trace[:,0],trace[:,1])
                        point_artists[foot*3+landmark].set_offsets(project(p[foot,t,landmark][None]));point_artists[foot*3+landmark].set_color(STATE_COLORS[state])
                    active_rings[foot].set_offsets(project(p[foot,t,idx][None]))
                txt.set_text('\n'.join(overlay))
            for cursor in timeline_artists:cursor.set_xdata([time_axis[t],time_axis[t]])
            fig.texts[0].set_color('black')
            writer.grab_frame()
    plt.close(fig);return path

def render_saved_outputs(out):
    saved=np.load(out/'stationary_counterfactual_motions.npz',allow_pickle=False)
    summary=json.loads((out/'sampling_and_motion_summary.json').read_text())['cases']
    vdir=out/'videos';vdir.mkdir(exist_ok=True);videos=[]
    arm_keys=(*ARMS,'recorded_reference')
    for ci,case in enumerate(summary):
        length=int(saved['lengths'][ci]);analysis={};metrics={}
        for ai,key in enumerate(arm_keys):
            analysis[key]={'joints':saved['world_joints'][ci,ai,:length],
                'points':saved['support_points'][ci,ai,:,:length],
                'j3_probs':saved['fitted_j3_state_probabilities'][ci,ai,:,:length].reshape(2*length,7),
                'b6_probs':saved['b6_state_probabilities'][ci,ai,:,:length].reshape(2*length,7)}
            raw=saved['conditioning_states'][ci,ai,:,:length]
            cond=None if key=='recorded_reference' else raw
            metrics[key]=run_condition_metrics(cond,analysis[key]['points'],analysis[key]['joints'])
        case['states_by_arm']={key:(None if key=='recorded_reference' else saved['conditioning_states'][ci,ai,:,:length])
            for ai,key in enumerate(arm_keys)}
        videos.append(render_case(case,vdir,analysis,metrics,length))
        print(f'{case["case_label"]}: rendered {length} frames with J3 annotations and archived A replay',flush=True)
    with zipfile.ZipFile(out/'stationary_contact_videos_annotated.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in videos:z.write(path,path.name)
    return videos

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');ap.add_argument('--output',default=str(ROOT/'research/stationary-contact-diagnostic'))
    ap.add_argument('--render-existing',action='store_true',help='Render saved arrays and diagnostic results without loading models or regenerating motion.')
    args=ap.parse_args();out=Path(args.output)
    if args.render_existing:
        render_saved_outputs(out);return
    device=torch.device(args.device)
    if device.type!='cuda' or not torch.cuda.is_available():raise RuntimeError(f'CUDA unavailable: {device}')
    torch.cuda.set_device(device);torch.set_num_threads(4)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);vdir=out/'videos';vdir.mkdir(exist_ok=True)
    manifest=json.loads(MANIFEST.read_text())
    if sha256(ARCHIVED)!=manifest['generated_array_sha256']:raise ValueError('archived Verified J3 array hash mismatch')
    panel=json.loads(PANEL.read_text())['items'];archived=np.load(ARCHIVED,allow_pickle=False)
    em=np.load(ROOT/'utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)[:67]
    es=np.load(ROOT/'utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)[:67]
    tm=torch.as_tensor(np.load(DATA/'Mean.npy').astype(np.float32),device=device);ts=torch.as_tensor(np.load(DATA/'Std.npy').astype(np.float32),device=device)
    emt=torch.as_tensor(em,device=device);est=torch.as_tensor(es,device=device)
    model,ae,posterior,saved=load_models(manifest,device);ui,b6,b6_path=load_b6_ui(device)
    cases=[];rng_states={};frame_records=[]
    normout=np.zeros((2,4,196,67),np.float32);jout=np.zeros((2,4,196,22,3),np.float32)
    pout=np.zeros((2,4,2,196,3,3),np.float32);qout=np.zeros((2,4,2,196,7),np.float32);bout=np.zeros_like(qout)
    priorout=np.zeros((2,2,196,7),np.float32);cout=np.full((2,4,2,196),-1,np.int16)
    for ci,(panel_i,motion_id,label) in enumerate(TARGETS):
        target=panel[panel_i]
        if target['motion_id']!=motion_id:raise ValueError(f'panel identity changed: {panel_i} {target["motion_id"]}')
        batch=panel[(panel_i//8)*8:(panel_i//8+1)*8]
        data=batch_generate(model,ae,posterior,batch,emt,est,tm,ts,device,archived)
        rng_states[label]=data['captured_rng'];length=int(target['frames']);geom=data['sampled_geometry'];prior=data['sampled_prior_probs'];
        states={'A_original_prior':data['sampled_states'],
            'B_flat_sticking':np.ones((2,length),np.int64),'C_flat_sliding':np.full((2,length),2,np.int64)}
        case={'case_label':label,'panel_index':panel_i,'motion_id':motion_id,'caption':target['caption'],'frames':length,
            'batch_seed':data['batch_seed'],'batch_panel_indices_sorted':data['batch_panel_indices_sorted'],
            'target_position_in_sorted_batch':data['target_position_in_sorted_batch'],'reproduction':data['reproduction'],
            'companion_invariance':data['companion_invariance'],'states_by_arm':states}
        text=model.encode_text([target['caption']]);ana={};mets={}
        for ai,arm in enumerate(ARMS):
            mot=data['conditioned_eval_motions'][arm]
            ana[arm]=motion_analysis(mot,length,geom,text,posterior,ui,b6,emt,est,panel_i,device)
            mets[arm]=run_condition_metrics(states[arm],ana[arm]['points'],ana[arm]['joints'])
            normout[ci,ai,:length]=mot[:length];jout[ci,ai,:length]=ana[arm]['joints'];pout[ci,ai,:,:length]=ana[arm]['points']
            qout[ci,ai,:,:length]=ana[arm]['j3_probs'].reshape(2,length,7);bout[ci,ai,:,:length]=ana[arm]['b6_probs']
            cout[ci,ai,:,:length]=states[arm];priorout[ci,:,:length]=prior
            frame_records.extend(frame_rows(case,arm,length,states[arm],prior,ana[arm],mets[arm]))
        ref=load_recorded_reference_motion(DATA,target,em,es,generated_a=data['conditioned_eval_motions']['A_original_prior'])
        ana['recorded_reference']=motion_analysis(ref,length,None,text,posterior,ui,b6,emt,est,panel_i,device)
        mets['recorded_reference']=run_condition_metrics(None,ana['recorded_reference']['points'],ana['recorded_reference']['joints'])
        normout[ci,3,:length]=ref[:length];jout[ci,3,:length]=ana['recorded_reference']['joints'];pout[ci,3,:,:length]=ana['recorded_reference']['points']
        qout[ci,3,:,:length]=ana['recorded_reference']['j3_probs'].reshape(2,length,7);bout[ci,3,:,:length]=ana['recorded_reference']['b6_probs']
        frame_records.extend(frame_rows(case,'recorded_reference',length,None,None,ana['recorded_reference'],mets['recorded_reference']))
        case['metrics']={k:{name:v for name,v in m.items() if not isinstance(v,np.ndarray)} for k,m in mets.items()}
        case['text_prior_state_probability_means']={
            'stick_1_3_5':float(prior[:,:,[1,3,5]].sum(-1).mean()),
            'slide_2_4_6':float(prior[:,:,[2,4,6]].sum(-1).mean()),'air_0':float(prior[...,0].mean())}
        case['sampled_prior_path_occupancy']={str(s):float((data['sampled_states']==s).mean()) for s in range(7)}
        case['sampled_geometry_by_foot']={'left':geom[:6].tolist(),'right':geom[6:].tolist()}
        cases.append((case,ana,mets,length));print(f'{label}: replay, B/C and J3/B6 analysis complete',flush=True)
    torch.save({'rng_after_contact_sampling_by_case':rng_states},out/'rng_states_after_contact_sampling.pt')
    np.savez_compressed(out/'stationary_counterfactual_motions.npz',normalized_eval_motions=normout,world_joints=jout,
        support_points=pout,fitted_j3_state_probabilities=qout,b6_state_probabilities=bout,
        sampled_prior_state_probabilities=priorout,conditioning_states=cout,
        lengths=np.asarray([c[0]['frames'] for c in cases],np.int32),panel_indices=np.asarray([c[0]['panel_index'] for c in cases]),
        motion_ids=np.asarray([c[0]['motion_id'] for c in cases]),arms=np.asarray((*ARMS,'recorded_reference')))
    summary_cases=[]
    for item in cases:
        serial=dict(item[0])
        serial['states_by_arm']={k:v.tolist() for k,v in serial['states_by_arm'].items()}
        summary_cases.append(serial)
    (out/'sampling_and_motion_summary.json').write_text(json.dumps({'cases':summary_cases},indent=2,allow_nan=False)+'\n')
    with (out/'frame_level_results.jsonl').open('w') as f:
        for row in frame_records:f.write(json.dumps(row,allow_nan=False)+'\n')
    videos=[render_case(c[0],vdir,c[1],c[2],c[3]) for c in cases]
    with zipfile.ZipFile(out/'stationary_contact_videos.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in videos:z.write(p,p.name)
    out_manifest={'cases':[{'panel_index':c[0]['panel_index'],'motion_id':c[0]['motion_id'],'label':c[0]['case_label'],
        'caption':c[0]['caption'],'frames':c[0]['frames'],'batch_seed':c[0]['batch_seed'],
        'batch_panel_indices_sorted':c[0]['batch_panel_indices_sorted']} for c in cases],
        'generation_manifest':str(MANIFEST),'generation_manifest_sha256':sha256(MANIFEST),
        'archived_array':str(ARCHIVED),'archived_array_sha256':sha256(ARCHIVED),
        'generator_checkpoint':manifest['generator_checkpoint'],'generator_checkpoint_sha256':manifest['generator_checkpoint_sha256'],
        'j3_ema_checkpoint':manifest['j3_checkpoint'],'j3_ema_checkpoint_sha256':manifest['j3_checkpoint_sha256'],
        'p3_checkpoint':manifest['corrected_p3_checkpoint'],'p3_checkpoint_sha256':manifest['corrected_p3_checkpoint_sha256'],
        'ae_checkpoint':manifest['autoencoder'],'ae_checkpoint_sha256':manifest['autoencoder_sha256'],
        'MAR':18,'reverse_diffusion':'DDPM50','CFG':4.5,'temperature':1.0,'device':torch.cuda.get_device_name(device),
        'batch_size':8,'batch_seed_rule':'first panel seed after stable descending token-length sort',
        'rng_capture':'Python, NumPy, Torch CPU, all CUDA RNG states captured immediately after contact sampling',
        'reproduction':{c[0]['case_label']:c[0]['reproduction'] for c in cases},
        'companion_invariance':{c[0]['case_label']:c[0]['companion_invariance'] for c in cases},
        'counterfactual_rule':'Only target valid-frame states changed; geometry and post-contact RNG restored.',
        'posterior_geometry':'sampled text-population geometry for generated motions; encoder posterior mean for recorded references',
        'b6_checkpoint':str(b6_path),'b6_checkpoint_sha256':sha256(b6_path),
        'files':{p.name:sha256(p) for p in (out/'stationary_counterfactual_motions.npz',out/'frame_level_results.jsonl',
            out/'sampling_and_motion_summary.json',out/'rng_states_after_contact_sampling.pt',out/'stationary_contact_videos.zip')}}
    (out/'diagnostic_manifest.json').write_text(json.dumps(out_manifest,indent=2,allow_nan=False)+'\n')
    print('DONE',out,flush=True)

if __name__=='__main__':main()
