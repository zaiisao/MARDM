"""Matched native PhysMARD training, with isolated RNG streams and milestone audits."""
import argparse, csv, hashlib, json, os, random, signal, subprocess, time
from pathlib import Path
import sys
import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from models.physical_likelihood import physical_nll
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric
from utils.train_utils import update_ema

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'frozen-velocity-counterbalance'))

DATA=Path('/disk4/jaehoon/HumanML3D')
NORMALIZER=DATA
AE='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'
POST='/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt'
PRIOR='/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt'
STEPS=(2025,2050,2100)
PROMPTS=['a person walks forward','a person runs forward','a person walks in a circle',
         'a person stands and waves their arms','a person jumps in place',
         'a person dances and steps side to side','a person walks backwards',
         'a person slides sideways along the floor','a person stands still in place']
LENGTHS=[120,100,140,100,80,140,120,100,100]
FAILURE_CAPTURE_DIR=None

def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)

def write_json(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def rng_digest(device):
    h=hashlib.sha256()
    h.update(torch.get_rng_state().numpy().tobytes())
    h.update(torch.cuda.get_rng_state(device).cpu().numpy().tobytes())
    return h.hexdigest()

def digest_state(model):
    h=hashlib.sha256()
    for n,p in model.named_parameters():
        if p.requires_grad:
            h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def compact_state(model):
    return {k:v for k,v in model.state_dict().items() if not k.startswith('clip_model.')}

def finite_gradient_summary(model):
    bad=[]
    for name,p in model.named_parameters():
        if p.grad is None:continue
        finite=torch.isfinite(p.grad)
        if not bool(finite.all()):
            values=p.grad[finite]
            bad.append(dict(name=name,shape=list(p.grad.shape),finite=int(finite.sum()),
                nan=int(torch.isnan(p.grad).sum()),inf=int(torch.isinf(p.grad).sum()),
                finite_abs_max=float(values.abs().max()) if values.numel() else None))
    return bad

def save_failure_state(out,step,model,ema,opt,sched,epoch,offset,batch,ix,stage,details):
    ckpt=out/f'failure_{stage}_{step:04d}.pt'
    torch.save(dict(mardm=compact_state(model),ema_mardm=compact_state(ema),
        opt_mardm=opt.state_dict(),scheduler=sched.state_dict(),
        total_it=step if stage=='after_optimizer' else step-1,
        epoch=epoch,offset=offset),ckpt)
    torch.save(dict(captions=batch[0],motion=batch[1].detach().cpu(),lengths=batch[2].detach().cpu(),
        batch_sha256=batch[3],indices=ix.tolist()),out/f'failure_batch_{step:04d}.pt')
    write_json(out/'failure.json',dict(failed_update=step,last_completed_update=step-1,
        failure_stage=stage,batch_sha256=batch[3],indices=ix.tolist(),
        indices_sha256=hashlib.sha256(ix.tobytes()).hexdigest(),details=details,
        recovery_checkpoint=str(ckpt)))

def initialize_from_ema(model,path):
    ck=torch.load(str(path),map_location='cpu',weights_only=False,mmap=True)
    source=ck['ema_mardm'];target=model.state_dict()
    target_names={k for k in target if not k.startswith('clip_model.')}
    common=sorted(set(source)&target_names)
    source_only=sorted(set(source)-target_names)
    target_only=sorted(target_names-set(source))
    bad_shapes=[(k,tuple(source[k].shape),tuple(target[k].shape))
                for k in common if source[k].shape!=target[k].shape]
    expected_source=sorted(k for k in source if k.startswith('contact_adapter.'))
    expected_target=['DiffMLPs.net.physical_embed.weight']
    if (len(common)!=160 or source_only!=expected_source or len(source_only)!=7 or
        target_only!=expected_target or bad_shapes):
        raise RuntimeError(f'initializer mismatch: common={len(common)}, source_only={source_only}, '
                           f'target_only={target_only}, shape_mismatches={bad_shapes}')
    for k in common:target[k]=source[k]
    target[expected_target[0]]=torch.zeros_like(target[expected_target[0]])
    model.load_state_dict(target,strict=True)
    info=dict(path=str(path.resolve()),checkpoint_sha256=sha256_file(path),
              total_it=int(ck.get('total_it',-1)),prediction=ck.get('prediction','xstart'),
              shared_non_clip_tensors=len(common),discarded_source_tensors=source_only,
              zeroed_target_tensors={expected_target[0]:list(target[expected_target[0]].shape)})
    del ck
    return info

def dataset(split,mean,std):
    return Text2MotionDataset(mean,std,str(DATA/(split+'.txt')),'t2m',
        str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)

def batch_at(ds,indices,random_seed,device):
    seed(random_seed)
    captions,motion,lengths=default_collate([ds[int(i)] for i in indices])
    h=hashlib.sha256(motion.numpy().tobytes())
    h.update(lengths.numpy().tobytes());h.update(json.dumps(captions).encode())
    return captions,motion.float().to(device),lengths.long().to(device),h.hexdigest()

def oracle_foot_velocity(motion,lens,geometry,states,token_count,temporal_stride,arm,random_seed,mean,std):
    """C2-aligned destination-frame support velocities, packed four frames/token."""
    if arm not in ('A','B','C'):raise ValueError(f'unknown oracle arm {arm}')
    device=motion.device;b,frames=motion.shape[:2]
    if temporal_stride!=4:raise RuntimeError(f'expected four frames per token, got {temporal_stride}')
    from run_replay import build_world_motion,support_points_from_world,selected_velocity
    world=build_world_motion(motion,lens,mean,std)
    points=support_points_from_world(world,lens,geometry)
    edges=selected_velocity(points,states)  # [B,foot,source edge,xy], destination-state support
    frame=torch.zeros((b,frames,4),device=device,dtype=motion.dtype)
    valid_edges=torch.arange(1,frames,device=device)[None] < lens[:,None]
    frame[:,1:]=edges.permute(0,2,1,3).reshape(b,frames-1,4)*valid_edges[...,None]
    if arm=='A':
        frame.zero_()
    elif arm=='C':
        shuffled=torch.zeros_like(frame)
        for bi in range(b):
            n=int(lens[bi]);generator=torch.Generator(device='cpu')
            generator.manual_seed((int(random_seed)+104729*(bi+1))%(2**63-1))
            order=torch.randperm(n,generator=generator).to(device)
            shuffled[bi,:n]=frame[bi,:n].index_select(0,order)
        frame=shuffled
    # Fixed 1 m/s scale; values remain in world m/s. First and padded frames are zero.
    return (frame[:,:token_count*temporal_stride].reshape(b,token_count,-1)/1.0).detach()


def shift_contact_condition(states,shift_frames,foot=None):
    """Shift only conditioning states, extending the boundary state without wrapping."""
    if not shift_frames:return states
    out=states.clone();feet=range(states.shape[1]) if foot is None else (foot,)
    for fidx in feet:
        if shift_frames>0:
            n=min(int(shift_frames),states.shape[-1]);out[:,fidx,n:]=states[:,fidx,:-n];out[:,fidx,:n]=states[:,fidx,:1]
        else:
            n=min(int(-shift_frames),states.shape[-1]);out[:,fidx,:-n]=states[:,fidx,n:];out[:,fidx,-n:]=states[:,fidx,-1:]
    return out


def objective(model,ae,post,batch,mean,std,c,random_seed,include_air_height=False,diagnose_air_height=False,
              velocity_condition=None,include_c2=False,return_prediction=False,oracle_arm=None,
              velocity_scale=1.0,return_details=False,mar_velocity_arm=None,mlp_velocity_arm=None,
              mar_velocity_scale=None,mlp_velocity_scale=None,mar_contact_states=None,
              mlp_contact_states=None,use_mar_conditioning=True,mar_state_shift=0,
              mlp_state_shift=0,mar_shift_foot=None,mlp_shift_foot=None):
    captions,motion,lens,_=batch;device=motion.device
    seed(random_seed)
    b,f=motion.shape[:2]
    diff=model.DiffMLPs.train_diffusion
    times=torch.randint(diff.num_timesteps,(model.diffmlps_batch_mul,b),device=device)
    with torch.no_grad():
        lat=ae.encode(motion)
        joints=recover_from_ric(motion*std+mean,22)
        sides=torch.arange(2,device=device).repeat(b)
        text=model.encode_text(captions)
        geom,states=post.sample_posterior(
            joints[:,:,[7,8]].transpose(1,2).reshape(2*b,f,3),
            joints[:,:,[10,11]].transpose(1,2).reshape(2*b,f,3),
            lens.repeat_interleave(2),sides,text.repeat_interleave(2,0))
        geom=geom.reshape(b,12);states=states.reshape(b,2,f)
        if oracle_arm is not None or mar_velocity_arm is not None or mlp_velocity_arm is not None:
            if mar_velocity_arm is None:mar_velocity_arm=oracle_arm
            if mlp_velocity_arm is None:mlp_velocity_arm=oracle_arm
            if mar_velocity_scale is None:mar_velocity_scale=velocity_scale
            if mlp_velocity_scale is None:mlp_velocity_scale=velocity_scale
            mlp_velocity_condition=oracle_foot_velocity(motion,lens,geom,states,lat.shape[-1],
                ae.temporal_stride,mlp_velocity_arm,random_seed,mean,std)*float(mlp_velocity_scale)
            mar_velocity_condition=oracle_foot_velocity(motion,lens,geom,states,lat.shape[-1],
                ae.temporal_stride,mar_velocity_arm,random_seed,mean,std)*float(mar_velocity_scale)
        else:
            mlp_velocity_condition=velocity_condition
            mar_velocity_condition=None
        if mlp_contact_states is None:mlp_contact_states=shift_contact_condition(states,mlp_state_shift,mlp_shift_foot)
        if mar_contact_states is None:mar_contact_states=shift_contact_condition(states,mar_state_shift,mar_shift_foot)
    trace=dict(states_sha256=hashlib.sha256(states.cpu().numpy().tobytes()).hexdigest(),
               geometry_sha256=hashlib.sha256(geom.cpu().numpy().tobytes()).hexdigest(),
               forward_rng_before=rng_digest(device))
    recon,pred=model.forward_loss(lat,captions,lens//ae.temporal_stride,geom,mlp_contact_states,times,
        cond_vector=text,velocity_condition=mlp_velocity_condition,mar_contact_states=mar_contact_states,
        mar_velocity_condition=mar_velocity_condition,use_mar_conditioning=use_mar_conditioning)
    trace['forward_rng_after']=rng_digest(device)
    r,_,l,d=pred.shape
    decoded=ae.decode(pred.reshape(r*b,l,d).transpose(1,2))
    variance=torch.exp(torch.as_tensor(diff.posterior_log_variance_clipped,device=device,dtype=torch.float32))
    try:
        terms=physical_nll(decoded,lens.repeat(r),mean,std,geom.repeat(r,1),states.repeat(r,1,1),
                           post.observation_likelihood,variance[times.reshape(-1)],c if c else .0001,
                           include_air_height=include_air_height,
                           diagnose_air_height=diagnose_air_height)
    except Exception as exc:
        if FAILURE_CAPTURE_DIR is not None:
            torch.save(dict(error=repr(exc),predicted_clean_latents=pred.detach().cpu(),
                decoded_normalized_ric=decoded.detach().cpu(),times=times.detach().cpu(),
                lengths=lens.detach().cpu(),geometry=geom.detach().cpu(),states=states.detach().cpu()),
                FAILURE_CAPTURE_DIR/'failure_forward_tensors.pt')
        raise
    if include_c2:
        import run_replay as replay
        r,b,frames=times.shape[0],motion.shape[0],motion.shape[1]
        rep_lengths=lens.repeat(r);rep_geom=geom.repeat(r,1);rep_states=states.repeat(r,1,1)
        pred_world=replay.build_world_motion(decoded,rep_lengths,mean,std)
        pred_points=replay.support_points_from_world(pred_world,rep_lengths,rep_geom)
        x=replay.selected_velocity(pred_points,rep_states)
        ref_world=recover_from_ric(motion.float()*std+mean,22)
        ref_points=replay.support_points_from_world(ref_world,lens,geom)
        y0=replay.selected_velocity(ref_points,states)
        x4=x.reshape(r,b,2,frames-1,2)
        y4=y0.unsqueeze(0).expand(r,-1,-1,-1,-1)
        state4=rep_states.reshape(r,b,2,frames)
        blocks=replay.candidate_blocks(x4.reshape(r*b,2,frames-1,2),
            y4.reshape(r*b,2,frames-1,2),state4.reshape(r*b,2,frames),rep_lengths)
        variance=torch.exp(torch.as_tensor(model.DiffMLPs.train_diffusion.posterior_log_variance_clipped,
                                           device=device,dtype=torch.float32))
        tau=float(post.observation_likelihood.scales()['stick_speed_sd'].detach())
        tau_flat=tau*torch.sqrt(variance[times.reshape(-1)]/c)
        denom=float(r*b)
        c2_air=replay.amplitude_component(blocks,tau_flat,denom,1.,lambda st:st==0)
        c2_slide=replay.amplitude_component(blocks,tau_flat,denom,1.,lambda st:st in (2,4,6))
        c2=c2_air+c2_slide
        trace['C2_AIR']=float(c2_air.detach());trace['C2_SLIDE']=float(c2_slide.detach())
        terms['C2']=c2
    if mlp_velocity_condition is not None:
        trace['velocity_condition_sha256']=hashlib.sha256(mlp_velocity_condition.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        trace['mlp_velocity_sha256']=trace['velocity_condition_sha256']
    if mar_velocity_condition is not None:
        trace['mar_velocity_sha256']=hashlib.sha256(mar_velocity_condition.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    trace['mlp_contact_sha256']=hashlib.sha256(mlp_contact_states.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    trace['mar_contact_sha256']=hashlib.sha256(mar_contact_states.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    if return_details:return recon,terms,times,trace,pred,states,geom
    if return_prediction:return recon,terms,times,trace,pred
    return recon,terms,times,trace

def grad_audit(model,ae,post,ds,mean,std,c,step,device):
    params=[p for p in model.parameters() if p.requires_grad]
    rows=[]
    # Four fixed validation batches, mixed native timesteps and matched noise across runs.
    for j in range(4):
        ix=np.random.default_rng(8500+j).choice(len(ds),8,replace=False)
        batch=batch_at(ds,ix,9000+j,device)
        recon,terms,times,_=objective(model,ae,post,batch,mean,std,c,19000+j)
        phys=sum(terms.values())
        rg=torch.autograd.grad(recon,params,retain_graph=True,allow_unused=True)
        pg=torch.autograd.grad(phys,params,allow_unused=True)
        rr=pp=dot=0.
        for a,b in zip(rg,pg):
            if a is not None:rr+=float(a.detach().square().sum())
            if b is not None:pp+=float(b.detach().square().sum())
            if a is not None and b is not None:dot+=float((a.detach()*b.detach()).sum())
        rows.append(dict(batch=j,source_indices=ix.tolist(),batch_sha256=batch[3],
            timesteps=times.cpu().tolist(),reconstruction=float(recon.detach()),
            physical=float(phys.detach()),components={k:float(v.detach()) for k,v in terms.items()},
            reconstruction_gradient_norm=rr**.5,physical_gradient_norm=pp**.5,
            cosine=dot/(rr*pp)**.5 if rr*pp>0 else None,
            physical_gradient_in_training=bool(c),diagnostic_c_pidm=c or .0001))
        del rg,pg,recon,terms,phys
    return rows

@torch.no_grad()
def generate(model,ae,prior,mean,std,step,device,out):
    seed(40000)
    lens=torch.tensor(LENGTHS,device=device)
    text=model.encode_text(PROMPTS)
    geom,states=prior.sample_prior(text,lens,int(lens.max()))
    # Reset after contact sampling to match native generation randomness across arms.
    seed(41000)
    z=model.generate(PROMPTS,lens//4,18,1.,geometry=geom,contact_states=states)
    decoded=ae.decode(z).float()*std+mean
    world=recover_from_ric(decoded,22)
    rows=[]
    for i,n in enumerate(LENGTHS):
        w=world[i,:n];st=states[i,:,:n]
        from models.foot_contact.geometry import foot_measurements,support_indices,classify_contact_transitions,STICK
        pts,_,_=foot_measurements(w[:,[7,8]].transpose(0,1),w[:,[10,11]].transpose(0,1),geom[i].reshape(2,6))
        ix=support_indices(st[:,1:])[...,None,None].expand(-1,-1,1,3)
        vel=(pts[:,1:].gather(2,ix)-pts[:,:-1].gather(2,ix)).squeeze(2)*20
        stick=classify_contact_transitions(st[:,:-1],st[:,1:])==STICK
        swing=(st[:,:-1]==0)&(st[:,1:]==0)
        jointvel=torch.diff(w,dim=0)*20
        footvel=jointvel[:,[7,8]].transpose(0,1)
        rootvel=jointvel[:,0][:,[0,2]]
        root_smooth=torch.nn.functional.avg_pool1d(rootvel.T[None],5,1,2,count_include_pad=False)[0].T
        supportvel=vel[:,:,[0,2]].permute(0,2,1)
        support_smooth=torch.nn.functional.avg_pool1d(supportvel,5,1,2,count_include_pad=False)
        support_hf=(supportvel-support_smooth).permute(0,2,1)
        stick_runs=[]
        stick_np=stick.cpu().numpy()
        for side in range(2):
            edges=np.diff(np.r_[False,stick_np[side],False].astype(np.int8))
            for start,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
                disp=vel[side,start:end][:,[0,2]].sum(0)/20
                stick_runs.append(float(disp.norm()*100))
        toevel=torch.diff(w[:,[7,8,10,11]],dim=0).permute(1,0,2)*20
        airmask=torch.cat([swing,swing],dim=0)
        rel=w-w[:,0:1]
        relvel=torch.diff(rel,dim=0)*20
        q05=torch.quantile(rel[:,1:],.05,dim=0);q95=torch.quantile(rel[:,1:],.95,dim=0)
        rows.append(dict(prompt=PROMPTS[i],length=n,
            sticking_cm_s=float(vel[stick][:,[0,2]].norm(dim=-1).mean()*100) if stick.any() else None,
            sticking_interval_count=len(stick_runs),
            sticking_interval_mean_net_cm=float(np.mean(stick_runs)) if stick_runs else None,
            sticking_high_frequency_velocity_rms_cm_s=float(support_hf[stick].norm(dim=-1).square().mean().sqrt()*100) if stick.any() else None,
            penetration_cm=float((-pts[...,1].amin(-1)).relu().mean()*100),
            airborne_clearance_cm=float(pts[:,1:,:,1].amin(-1)[swing].mean()*100) if swing.any() else None,
            airborne_ankle_toe_speed_m_s=float(toevel[airmask].norm(dim=-1).mean()) if airmask.any() else None,
            root_displacement_m=float((w[-1,0,[0,2]]-w[0,0,[0,2]]).norm()),
            root_travel_m=float(jointvel[:,0,[0,2]].norm(dim=-1).sum()/20),
            root_speed_m_s=float(rootvel.norm(dim=-1).mean()),
            sustained_root_speed_m_s=float(root_smooth.norm(dim=-1).mean()),
            high_frequency_root_velocity_rms_m_s=float((rootvel-root_smooth).square().sum(-1).mean().sqrt()),
            joint_speed_m_s=float(jointvel.norm(dim=-1).mean()),
            root_relative_joint_speed_m_s=float(relvel[:,1:].norm(dim=-1).mean()),
            root_relative_joint_rom_m=float((q95-q05).norm(dim=-1).mean()),
            swing_speed_m_s=float(footvel[swing].norm(dim=-1).mean()) if swing.any() else None))
    np.savez_compressed(out/f'generated_{step:04d}.npz',world=world.cpu().numpy(),
                        states=states.cpu().numpy(),geometry=geom.cpu().numpy(),lengths=LENGTHS)
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--c',type=float,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--init-checkpoint',type=Path);ap.add_argument('--resume',type=Path)
    ap.add_argument('--device',default='cuda:0');ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--end-step',type=int,default=2100)
    ap.add_argument('--include-air-height',action='store_true')
    ap.add_argument('--skip-resume-eval',action='store_true')
    ap.add_argument('--oracle-arm',choices=('A','B','C'))
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not a.resume or a.init_checkpoint:
        raise ValueError('this controlled continuation requires --resume and forbids --init-checkpoint')
    expected_end=2010 if a.oracle_arm else 2100
    if a.c!=0.0003890523122530724 or a.batch_size!=64 or a.end_step!=expected_end:
        raise ValueError(f'the matched experiment requires c_PIDM=0.0003890523122530724, batch_size=64, and end_step={expected_end}')
    global FAILURE_CAPTURE_DIR
    FAILURE_CAPTURE_DIR=a.out
    if a.init_checkpoint and a.resume:raise ValueError('--init-checkpoint and --resume are mutually exclusive')
    device=torch.device(a.device);torch.cuda.set_device(device);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    seed(3407)
    mean_np=np.load(NORMALIZER/'Mean.npy').astype('float32');std_np=np.load(NORMALIZER/'Std.npy').astype('float32')
    train=dataset('train',mean_np,std_np);val=dataset('val',mean_np,std_np)
    mean=torch.tensor(mean_np,device=device);std=torch.tensor(std_np,device=device)
    seed(3407)
    ae=AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['ae'],strict=True)
    ae.to(device).eval().requires_grad_(False)
    post=ContactModel();post.load_state_dict(torch.load(POST,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    post.to(device).eval().requires_grad_(False)
    prior=ContactModel();prior.load_state_dict(torch.load(PRIOR,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    prior.to(device).eval().requires_grad_(False)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',
        temporal_stride=ae.temporal_stride,contact_model=post,
        velocity_conditioning=bool(a.oracle_arm),contact_conditioning=bool(a.oracle_arm)).to(device)
    init_info=initialize_from_ema(model,a.init_checkpoint) if a.init_checkpoint else None
    import copy
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    velocity_weight=model.DiffMLPs.net.velocity_embed.weight if a.oracle_arm else None
    mar_params=list(model.contact_adapter.parameters()) if a.oracle_arm else []
    added_ids={id(p) for p in mar_params}
    if velocity_weight is not None:added_ids.add(id(velocity_weight))
    shared_params=[p for p in model.parameters() if id(p) not in added_ids]
    opt=torch.optim.AdamW(shared_params if a.oracle_arm else model.parameters(),
                          lr=2e-5,betas=(.9,.99),weight_decay=0.)
    sched=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=[50000],gamma=.1)
    milestones=(2001,2005,2010) if a.oracle_arm else STEPS
    init_hash=digest_state(model)
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parents[2],text=True).strip()
    config=dict(c_pidm=a.c,seed=3407,batch_size=a.batch_size,
        lr=2e-5,betas=[.9,.99],weight_decay=0.,warmup=0,ema=.999,clip_norm=1.0,
        init_sha256=None,resume_checkpoint_sha256=sha256_file(a.resume),
        train_size=len(train),val_size=len(val),ae=AE,posterior=POST,
        ae_sha256=sha256_file(AE),posterior_sha256=sha256_file(POST),prior_sha256=sha256_file(PRIOR),
        normalizer=str(NORMALIZER),mean_sha256=sha256_file(NORMALIZER/'Mean.npy'),
        std_sha256=sha256_file(NORMALIZER/'Std.npy'),initialization=init_info,
        prior=PRIOR,device=str(device),steps=a.end_step,checkpoint_steps=milestones,
        include_air_height=bool(a.include_air_height or bool(a.oracle_arm)),
        oracle_arm=a.oracle_arm,velocity_condition_dim=(ae.temporal_stride*4 if a.oracle_arm else None),
        oracle_velocity_lr=(2e-4 if a.oracle_arm else None),mar_physical_lr=(1e-3 if a.oracle_arm else None),
        mar_contact_conditioning=bool(a.oracle_arm),velocity_shuffle_seed=761903,
        control_diagnostic_c=.0001,training_rng='per-step data and forward seeds; native losses',
        source_commit=source_commit)
    if not (a.resume and (a.out/'config.json').exists()):write_json(a.out/'config.json',config)
    order=None;epoch=0;offset=0;start=0;t0=time.time()
    if a.resume:
        if sha256_file(a.resume)!='0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1':
            raise RuntimeError('resume checkpoint SHA-256 does not match the prescribed update-2000 P checkpoint')
        ck=torch.load(a.resume,map_location='cpu',weights_only=False)
        if int(ck['total_it'])!=2000 or int(ck['epoch'])!=6 or int(ck['offset'])!=5440:
            raise RuntimeError(f'unexpected resume position: {ck["total_it"]}/{ck["epoch"]}/{ck["offset"]}')
        for module,key in ((model,'mardm'),(ema,'ema_mardm')):
            missing,unexpected=module.load_state_dict(ck[key],strict=False)
            allowed_missing=lambda n:(n.startswith('clip_model.') or
                (a.oracle_arm and (n=='DiffMLPs.net.velocity_embed.weight' or n.startswith('contact_adapter.'))))
            assert not unexpected and all(allowed_missing(n) for n in missing), (missing,unexpected)
            if a.oracle_arm and not torch.equal(module.DiffMLPs.net.velocity_embed.weight,
                                                torch.zeros_like(module.DiffMLPs.net.velocity_embed.weight)):
                raise RuntimeError('new oracle projection must remain zero at update 2000')
            if a.oracle_arm and (module.contact_adapter.output.weight.abs().max()!=0 or module.contact_adapter.output.bias.abs().max()!=0):
                raise RuntimeError('new MAR residual output must be zero at update 2000')
        opt.load_state_dict(ck['opt_mardm']);sched.load_state_dict(ck['scheduler'])
        if a.oracle_arm:
            opt.add_param_group(dict(params=[velocity_weight],lr=2e-4,betas=(.9,.99),
                                     weight_decay=0.,oracle_velocity=True))
            opt.add_param_group(dict(params=mar_params,lr=1e-3,betas=(.9,.999),
                                     weight_decay=0.,mar_physical=True))
            sched.base_lrs.extend([2e-4,1e-3]);sched._last_lr.extend([2e-4,1e-3])
        if 'rng_python' in ck:
            random.setstate(ck['rng_python']);np.random.set_state(ck['rng_numpy'])
            torch.set_rng_state(ck['rng_torch'])
            saved_cuda_rng=ck['rng_cuda']
            if len(saved_cuda_rng)==torch.cuda.device_count():
                torch.cuda.set_rng_state_all(saved_cuda_rng)
            elif a.oracle_arm:
                # Isolated per-arm GPU processes expose one device. Use the same
                # saved stream for all arms; batch/objective draws are reseeded
                # by global update below, preserving matched stochastic inputs.
                torch.cuda.set_rng_state(saved_cuda_rng[0],device=device)
            else:
                raise RuntimeError(f'checkpoint has {len(saved_cuda_rng)} CUDA RNG streams but {torch.cuda.device_count()} devices are visible')
        start=ck['total_it'];epoch=ck['epoch'];offset=ck['offset']
        order=np.random.default_rng(3407+epoch-1).permutation(len(train))
        del ck
        model.eval()
        if not a.skip_resume_eval and not (a.out/f'metrics_{start:04d}.json').exists():
            samples=generate(model,ae,prior,mean,std,start,device,a.out)
            write_json(a.out/f'metrics_{start:04d}.json',samples)
        print(f'resumed from {start}',flush=True)
    elif a.init_checkpoint:
        torch.save(dict(mardm=compact_state(model),ema_mardm=compact_state(ema),
            opt_mardm=opt.state_dict(),scheduler=sched.state_dict(),total_it=0,epoch=0,offset=0,
            rng_python=random.getstate(),rng_numpy=np.random.get_state(),rng_torch=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state_all()),
            a.out/'step_0000.pt')
        model.eval()
        audits=grad_audit(model,ae,post,val,mean,std,a.c,0,device)
        write_json(a.out/'grad_0000.json',audits)
        samples=generate(model,ae,prior,mean,std,0,device,a.out)
        write_json(a.out/'metrics_0000.json',samples)
        print('completed checkpoint and evaluation 0',flush=True)
    last_complete=dict(step=start,epoch=epoch,offset=offset)
    def save_interruption(signum,frame):
        step=last_complete['step']
        ckpt=a.out/f'interrupted_{step:04d}.pt'
        torch.save(dict(mardm=compact_state(model),ema_mardm=compact_state(ema),
            opt_mardm=opt.state_dict(),scheduler=sched.state_dict(),total_it=step,
            epoch=last_complete['epoch'],offset=last_complete['offset'],
            rng_python=random.getstate(),rng_numpy=np.random.get_state(),
            rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all()),ckpt)
        write_json(a.out/'interrupted.json',dict(signal=int(signum),last_completed_update=step,
            recovery_checkpoint=str(ckpt)))
        raise SystemExit(128+signum)
    signal.signal(signal.SIGINT,save_interruption);signal.signal(signal.SIGTERM,save_interruption)
    with (a.out/'training.jsonl').open('a' if a.resume else 'w',buffering=1) as log:
      if start!=2000 or a.end_step-start!=100:
        if not (a.oracle_arm and start==2000 and a.end_step-start==10):
            raise ValueError(f'continuation must start at global update 2000 with its configured budget; got {start}->{a.end_step}')
      for step in range(start+1,a.end_step+1):
        if order is None or offset+a.batch_size>len(train):
            order=np.random.default_rng(3407+epoch).permutation(len(train));epoch+=1;offset=0
        offset_before=offset
        ix=order[offset:offset+a.batch_size];offset+=a.batch_size
        batch=batch_at(train,ix,100000+step,device)
        model.train();model.clip_model.eval()
        for group in opt.param_groups:
            group['lr']=2e-4 if group.get('oracle_velocity',False) else (1e-3 if group.get('mar_physical',False) else 2e-5)
        opt.zero_grad(set_to_none=True)
        velocity_before=velocity_weight.detach().clone() if velocity_weight is not None else None
        mar_before=[p.detach().clone() for p in mar_params]
        try:
            recon,terms,times,trace=objective(model,ae,post,batch,mean,std,a.c,200000+step,
                include_air_height=(a.include_air_height or bool(a.oracle_arm)),diagnose_air_height=True,
                oracle_arm=a.oracle_arm,include_c2=bool(a.oracle_arm))
        except Exception as exc:
            finite=[n for n,p in model.named_parameters() if not bool(torch.isfinite(p).all())]
            fail_ckpt=a.out/f'failure_before_update_{step:04d}.pt'
            torch.save(dict(mardm=compact_state(model),ema_mardm=compact_state(ema),
                opt_mardm=opt.state_dict(),scheduler=sched.state_dict(),total_it=step-1,
                epoch=epoch,offset=offset_before),fail_ckpt)
            write_json(a.out/'failure.json',dict(failed_update=step,last_completed_update=step-1,
                exception=repr(exc),batch_sha256=batch[3],indices=ix.tolist(),
                indices_sha256=hashlib.sha256(ix.tobytes()).hexdigest(),
                timestep_values_if_available='captured in failure_forward_tensors.pt',
                nonfinite_parameter_names=finite,recovery_checkpoint=str(fail_ckpt)))
            raise
        phys=sum(v for k,v in terms.items() if k!='air_height' or a.include_air_height or bool(a.oracle_arm))
        loss=recon+phys if a.c else recon
        if not torch.isfinite(loss):raise RuntimeError(f'nonfinite loss at {step}')
        loss.backward()
        group_grad_norm=lambda ps:float(torch.stack([p.grad.detach().float().square().sum() for p in ps if p.grad is not None]).sum().sqrt()) if any(p.grad is not None for p in ps) else 0.
        velocity_grad_pre=group_grad_norm([velocity_weight]) if velocity_weight is not None else 0.
        mar_grad_pre=group_grad_norm(mar_params) if mar_params else 0.
        bad_gradients=finite_gradient_summary(model) if step>=470 else []
        if bad_gradients:
            save_failure_state(a.out,step,model,ema,opt,sched,epoch,offset_before,batch,ix,
                'before_optimizer',dict(nonfinite_gradient_count=len(bad_gradients),
                                        nonfinite_gradients=bad_gradients))
            raise RuntimeError(f'nonfinite gradients before optimizer step {step}')
        preclip_grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        clipping_activated=bool(preclip_grad_norm.item()>1.0)
        clip_multiplier=min(1.,1./float(preclip_grad_norm)) if float(preclip_grad_norm)>0 else 1.
        opt.step()
        velocity_delta=float((velocity_weight.detach()-velocity_before).norm()) if velocity_weight is not None else 0.
        mar_delta=float(torch.stack([(p.detach()-q).float().square().sum() for p,q in zip(mar_params,mar_before)]).sum().sqrt()) if mar_params else 0.
        bad_parameters=[n for n,p in model.named_parameters() if not bool(torch.isfinite(p).all())] if step>=470 else []
        if bad_parameters:
            save_failure_state(a.out,step,model,ema,opt,sched,epoch,offset,batch,ix,
                'after_optimizer',dict(nonfinite_parameters=bad_parameters))
            raise RuntimeError(f'nonfinite parameters after optimizer step {step}')
        sched.step();update_ema(model,ema,.999)
        last_complete.update(step=step,epoch=epoch,offset=offset)
        log.write(json.dumps(dict(step=step,reconstruction=float(recon.detach()),
            physical=float(phys.detach()),components={k:float(v.detach()) for k,v in terms.items()},
            preclip_grad_norm=float(preclip_grad_norm.detach()),clipping_activated=clipping_activated,
            objective=float(loss.detach()),data_sha256=batch[3],indices_sha256=hashlib.sha256(ix.tobytes()).hexdigest(),
            timestep_sha256=hashlib.sha256(times.cpu().numpy().tobytes()).hexdigest(),
            **trace,
            air_height=float(terms['air_height'].detach()),include_air_height=bool(a.include_air_height or bool(a.oracle_arm)),
            velocity_gradient_preclip=velocity_grad_pre,velocity_gradient_postclip=velocity_grad_pre*clip_multiplier,
            mar_gradient_preclip=mar_grad_pre,mar_gradient_postclip=mar_grad_pre*clip_multiplier,
            velocity_update_norm=velocity_delta,mar_update_norm=mar_delta,
            velocity_projection_norm=float(velocity_weight.detach().norm()) if velocity_weight is not None else 0.,
            physical_projection_norm=float(model.DiffMLPs.net.physical_embed.weight.detach().norm()),
            mar_output_projection_norm=float(model.contact_adapter.output.weight.detach().norm()) if a.oracle_arm else 0.,
            mar_velocity_projection_norm=float(model.contact_adapter.velocity_projection.weight.detach().norm()) if a.oracle_arm else 0.,
            mar_contact_parameter_count=sum(p.numel() for p in mar_params),
            mar_learning_rate=1e-3 if a.oracle_arm else None,
            elapsed=time.time()-t0))+'\n')
        if step%50==0:print(f'c={a.c} step={step} elapsed={time.time()-t0:.1f}',flush=True)
        if step in milestones:
            torch.save(dict(mardm=compact_state(model),ema_mardm=compact_state(ema),
                opt_mardm=opt.state_dict(),scheduler=sched.state_dict(),total_it=step,
                epoch=epoch,offset=offset,rng_python=random.getstate(),rng_numpy=np.random.get_state(),
                rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all()),a.out/f'step_{step:04d}.pt')
            model.eval()
            if not a.oracle_arm:
                audits=grad_audit(model,ae,post,val,mean,std,a.c,step,device)
                write_json(a.out/f'grad_{step:04d}.json',audits)
                samples=generate(model,ae,prior,mean,std,step,device,a.out)
                write_json(a.out/f'metrics_{step:04d}.json',samples)
            print(f'completed checkpoint {step}',flush=True)
if __name__=='__main__':main()
