"""Matched native PhysMARD training, with isolated RNG streams and milestone audits."""
import argparse, csv, hashlib, json, os, random, signal, subprocess, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate
from models.AE import AE_models
from models.MARDM import MARDM_models, cosine_schedule
from models.foot_contact import ContactModel
from models.physical_likelihood import physical_nll
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric
from utils.train_utils import update_ema

# Reuse the already parity-checked native DDPM unroll and nested-mask trimming.
DIFFGEN=Path(__file__).resolve().parents[1]/'mar-differentiable-feasibility'
import sys
sys.path.insert(0,str(DIFFGEN))
from mar_probe import differentiable_rollout

DATA=Path('/tmp/physmard-gradient-audit/data/HumanML3D')
NORMALIZER=Path('/home/sogang/jaehoon/MARDM/datasets/HumanML3D')
AE='/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'
POST='/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt'
PRIOR='/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt'
STEPS=(100,500,1000,1500,2000)
C_STEPS=(10,25,50,100)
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

def objective(model,ae,post,batch,mean,std,c,random_seed,generated=False):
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
    recon,pred=model.forward_loss(lat,captions,lens//ae.temporal_stride,geom,states,times,cond_vector=text)
    if generated:
        # C keeps the exact B reconstruction forward and posterior conditioning,
        # but replaces B's intermediate-x0 physical evaluation below.
        return recon,(text,geom,states),times
    r,_,l,d=pred.shape
    decoded=ae.decode(pred.reshape(r*b,l,d).transpose(1,2))
    variance=torch.exp(torch.as_tensor(diff.posterior_log_variance_clipped,device=device,dtype=torch.float32))
    try:
        terms=physical_nll(decoded,lens.repeat(r),mean,std,geom.repeat(r,1),states.repeat(r,1,1),
                           post.observation_likelihood,variance[times.reshape(-1)],c if c else .0001)
    except Exception as exc:
        if FAILURE_CAPTURE_DIR is not None:
            torch.save(dict(error=repr(exc),predicted_clean_latents=pred.detach().cpu(),
                decoded_normalized_ric=decoded.detach().cpu(),times=times.detach().cpu(),
                lengths=lens.detach().cpu(),geometry=geom.detach().cpu(),states=states.detach().cpu()),
                FAILURE_CAPTURE_DIR/'failure_forward_tensors.pt')
        raise
    return recon,terms,times

def generated_physics(model,ae,post,batch,conditioning,mean,std,effective_variance,c_pidm,step,microbatch=8,
                      student_velocity_nu=None):
    """C likelihood on a fully generated native DDPM motion, never GT tokens."""
    _captions,motion,lengths,_=batch;device=motion.device
    text,geometry,states=conditioning
    b=len(lengths);k=min(int(microbatch),b)
    # This local NumPy stream samples from the same 64-example reconstruction batch.
    selected=np.random.default_rng(640000+step).choice(b,size=k,replace=False)
    selected=torch.as_tensor(selected,device=device,dtype=torch.long)
    lens=lengths[selected];latent_lens=lens//ae.temporal_stride
    text=text[selected];geometry=geometry[selected];states=states[selected]
    token_count=int(latent_lens.max().item())
    pad=torch.arange(token_count,device=device)[None]>=latent_lens[:,None]
    mask_generator=torch.Generator(device=device).manual_seed(650000+step)
    priority=torch.rand((k,token_count),device=device,generator=mask_generator).masked_fill(pad,1e5)
    ranks=priority.argsort(1).argsort(1)
    schedule=torch.linspace(0,1,18,device=device)
    counts=(cosine_schedule(schedule)[:,None]*latent_lens[None]).round().long().clamp_min(1)
    masks=ranks[None]<counts[...,None]
    was_training=model.training
    model.eval()  # deployment CFG=1 behavior; eval mode remains differentiable
    try:
        z,rounds,token_predictions,network_calls=differentiable_rollout(
            model,text,latent_lens,geometry,states,masks,
            model.DiffMLPs.gen_diffusion,trim=True,use_checkpoint=True,
            method='ddpm',seed=660000+step)
        del rounds
        decoded=ae.decode(z.transpose(1,2))
        # The harmonic training variance preserves B's expected c/variance
        # precision without changing B's c_PIDM or adopting unit variance.
        terms=physical_nll(decoded,lens,mean,std,geometry,states,
            post.observation_likelihood,torch.full((k,),effective_variance,device=device),c_pidm,
            sticking_velocity_nu=student_velocity_nu)
    finally:
        model.train(was_training);model.clip_model.eval()
    return terms,selected.detach().cpu().tolist(),token_predictions,network_calls

def selected_gradient_diagnostics(model,rec_grads,names):
    named=dict(model.named_parameters());out={}
    for name in names:
        p=named[name];g0=rec_grads.get(name);gt=p.grad
        if g0 is None or gt is None:
            out[name]=dict(reconstruction_norm=None,physics_norm=None,cosine=None);continue
        gp=gt.detach()-g0
        n0=g0.norm();np_=gp.norm();den=(n0*np_).clamp_min(1e-12)
        out[name]=dict(reconstruction_norm=float(n0),physics_norm=float(np_),
                       cosine=float((g0*gp).sum()/den))
    return out

def grad_audit(model,ae,post,ds,mean,std,c,step,device):
    params=[p for p in model.parameters() if p.requires_grad]
    rows=[]
    # Four fixed validation batches, mixed native timesteps and matched noise across runs.
    for j in range(4):
        ix=np.random.default_rng(8500+j).choice(len(ds),8,replace=False)
        batch=batch_at(ds,ix,9000+j,device)
        recon,terms,times=objective(model,ae,post,batch,mean,std,c,19000+j)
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
    ap.add_argument('--generated-physics',action='store_true',
        help='Arm C: replace intermediate-x0 physics with the differentiable full DDPM generation objective')
    ap.add_argument('--physics-microbatch',type=int,default=8)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    global FAILURE_CAPTURE_DIR
    FAILURE_CAPTURE_DIR=a.out
    if a.init_checkpoint and a.resume:raise ValueError('--init-checkpoint and --resume are mutually exclusive')
    if a.generated_physics and (a.init_checkpoint is not None or a.resume is None):
        raise ValueError('Arm C requires --resume from the common update-0 A/B checkpoint')
    if a.generated_physics:
        if a.c!=0.0003890523122530724:
            raise ValueError('Arm C keeps the historical B c_PIDM exactly')
        if sha256_file(a.resume)!='0acda170e41491c02f027722bd7d2f6088a2dba98428e8a06c515879ba0c21f1':
            raise ValueError('Arm C must resume from the verified common A/B update-0 checkpoint')
    if a.generated_physics and a.batch_size!=64:
        raise ValueError('Arm C preserves the matched reconstruction batch size 64')
    if not 1<=a.physics_microbatch<=a.batch_size:raise ValueError('invalid physics microbatch')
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
        temporal_stride=ae.temporal_stride,contact_model=post).to(device)
    init_info=initialize_from_ema(model,a.init_checkpoint) if a.init_checkpoint else None
    import copy
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,betas=(.9,.99),weight_decay=0.)
    sched=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=[50000],gamma=.1)
    init_hash=digest_state(model)
    train_variance=torch.exp(torch.as_tensor(model.DiffMLPs.train_diffusion.posterior_log_variance_clipped,
                                              dtype=torch.float64,device='cpu'))
    expected_inverse_variance=float(train_variance.reciprocal().mean())
    effective_variance=1.0/expected_inverse_variance
    effective_precision=a.c*expected_inverse_variance if a.generated_physics else a.c
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parents[2],text=True).strip()
    config=dict(arm='C_fully_generated' if a.generated_physics else 'legacy_runner_arm',
        c_pidm=a.c,generated_effective_precision=effective_precision,
        b_training_timestep_count=model.DiffMLPs.train_diffusion.num_timesteps,
        b_timestep_draw='uniform torch.randint; no physical importance weights',
        expected_inverse_posterior_variance=expected_inverse_variance,
        generated_effective_variance=effective_variance,physics_microbatch=a.physics_microbatch,
        seed=3407,batch_size=a.batch_size,
        lr=2e-5,betas=[.9,.99],weight_decay=0.,warmup=0,ema=.999,clip_norm=1.0,
        init_sha256=init_hash,train_size=len(train),val_size=len(val),ae=AE,posterior=POST,
        ae_sha256=sha256_file(AE),posterior_sha256=sha256_file(POST),prior_sha256=sha256_file(PRIOR),
        normalizer=str(NORMALIZER),mean_sha256=sha256_file(NORMALIZER/'Mean.npy'),
        std_sha256=sha256_file(NORMALIZER/'Std.npy'),initialization=init_info,
        prior=PRIOR,device=str(device),steps=100 if a.generated_physics else 2000,
        checkpoint_steps=(0,)+C_STEPS if a.generated_physics else (0,)+STEPS,
        control_diagnostic_c=.0001,training_rng='per-step data and forward seeds; native losses',
        source_commit=source_commit,resume_checkpoint=str(a.resume) if a.resume else None,
        resume_checkpoint_sha256=sha256_file(a.resume) if a.resume else None,
        generated_sampler='18 MAR x 50 native DDPM; CFG=1; trimmed nested masks; activation checkpointing')
    if not (a.resume and (a.out/'config.json').exists()):write_json(a.out/'config.json',config)
    order=None;epoch=0;offset=0;start=0;t0=time.time()
    if a.resume:
        ck=torch.load(str(a.resume),map_location='cpu',weights_only=False,mmap=True)
        for module,key in ((model,'mardm'),(ema,'ema_mardm')):
            missing,unexpected=module.load_state_dict(ck[key],strict=False)
            assert not unexpected and all(n.startswith('clip_model.') for n in missing)
        opt.load_state_dict(ck['opt_mardm']);sched.load_state_dict(ck['scheduler'])
        if 'rng_python' in ck:
            random.setstate(ck['rng_python']);np.random.set_state(ck['rng_numpy'])
            torch.set_rng_state(ck['rng_torch']);torch.cuda.set_rng_state_all(ck['rng_cuda'])
        start=ck['total_it'];epoch=ck['epoch'];offset=ck['offset']
        order=(None if epoch==0 and offset==0 else
               np.random.default_rng(3407+epoch-1).permutation(len(train)))
        del ck
        if a.generated_physics:
            config['init_sha256']=digest_state(model)
            config['common_update0_state_sha256']=config['init_sha256']
            write_json(a.out/'config.json',config)
            if start==0 and not (a.out/'step_0000.pt').exists():
                torch.save(dict(mardm=compact_state(model),ema_mardm=compact_state(ema),
                    opt_mardm=opt.state_dict(),scheduler=sched.state_dict(),total_it=0,epoch=epoch,offset=offset,
                    rng_python=random.getstate(),rng_numpy=np.random.get_state(),rng_torch=torch.get_rng_state(),
                    rng_cuda=torch.cuda.get_rng_state_all()),a.out/'step_0000.pt')
        model.eval()
        if a.generated_physics:
            for weight_name,evaluated in (('raw',model),('ema',ema)):
                eval_out=a.out/'nine_prompt'/weight_name;eval_out.mkdir(parents=True,exist_ok=True)
                samples=generate(evaluated,ae,prior,mean,std,start,device,eval_out)
                write_json(eval_out/f'metrics_{start:04d}.json',samples)
        elif not (a.out/f'metrics_{start:04d}.json').exists():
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
      for step in range(start+1,(101 if a.generated_physics else 2001)):
        torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
        update_t0=time.time()
        if order is None or offset+a.batch_size>len(train):
            order=np.random.default_rng(3407+epoch).permutation(len(train));epoch+=1;offset=0
        offset_before=offset
        ix=order[offset:offset+a.batch_size];offset+=a.batch_size
        batch=batch_at(train,ix,100000+step,device)
        model.train();model.clip_model.eval()
        for group in opt.param_groups:group['lr']=2e-5
        opt.zero_grad(set_to_none=True)
        diagnostics=None;micro_indices=[];token_predictions=network_calls=0
        diagnostic_names=['DiffMLPs.net.physical_embed.weight','input_process.poseEmbedding.weight',
                          'MARTransformer.0.adaLN_modulation.1.weight']
        diagnostic_step=a.generated_physics and step in (1,100)
        try:
            if a.generated_physics:
                recon,conditioning,times=objective(model,ae,post,batch,mean,std,a.c,200000+step,generated=True)
                reconstruction_value=float(recon.detach())
                # Backpropagate and release the unchanged B reconstruction graph
                # before constructing C's more expensive generated-motion graph.
                recon.backward()
                reconstruction_global_norm=float(torch.stack([
                    p.grad.detach().float().square().sum() for p in model.parameters() if p.grad is not None
                ]).sum().sqrt())
                rec_grads={name:dict(model.named_parameters())[name].grad.detach().clone()
                           for name in diagnostic_names if diagnostic_step and dict(model.named_parameters())[name].grad is not None}
                del recon
                terms,micro_indices,token_predictions,network_calls=generated_physics(
                    model,ae,post,batch,conditioning,mean,std,effective_variance,a.c,
                    step,a.physics_microbatch)
                phys=sum(terms.values());total_loss=reconstruction_value+float(phys.detach())
                if not np.isfinite(total_loss) or not torch.isfinite(phys):
                    raise RuntimeError(f'nonfinite C loss at update {step}')
                phys.backward()
                if diagnostic_step:
                    diagnostics=selected_gradient_diagnostics(model,rec_grads,diagnostic_names)
                    diagnostics['reconstruction_global_gradient_norm']=reconstruction_global_norm
                    if step==1:
                        for name in diagnostic_names:
                            value=diagnostics[name]
                            if value['physics_norm'] is None or not np.isfinite(value['physics_norm']) or value['physics_norm']<=0:
                                raise RuntimeError(f'physical gradient failed to reach {name}')
                        if any(p.grad is not None for p in ae.parameters()):
                            raise RuntimeError('frozen AE received parameter gradients')
                        if any(p.grad is not None for p in post.parameters()):
                            raise RuntimeError('frozen contact posterior received parameter gradients')
            else:
                recon,terms,times=objective(model,ae,post,batch,mean,std,a.c,200000+step)
                phys=sum(terms.values());loss=recon+phys if a.c else recon
                if not torch.isfinite(loss):raise RuntimeError(f'nonfinite loss at {step}')
                reconstruction_value=float(recon.detach());total_loss=float(loss.detach())
                loss.backward()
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
        bad_gradients=finite_gradient_summary(model) if (a.generated_physics or step>=470) else []
        if bad_gradients:
            save_failure_state(a.out,step,model,ema,opt,sched,epoch,offset_before,batch,ix,
                'before_optimizer',dict(nonfinite_gradient_count=len(bad_gradients),
                                        nonfinite_gradients=bad_gradients))
            raise RuntimeError(f'nonfinite gradients before optimizer step {step}')
        preclip_grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        clipping_activated=bool(preclip_grad_norm.item()>1.0)
        opt.step()
        bad_parameters=[n for n,p in model.named_parameters() if not bool(torch.isfinite(p).all())] if (a.generated_physics or step>=470) else []
        if bad_parameters:
            save_failure_state(a.out,step,model,ema,opt,sched,epoch,offset,batch,ix,
                'after_optimizer',dict(nonfinite_parameters=bad_parameters))
            raise RuntimeError(f'nonfinite parameters after optimizer step {step}')
        sched.step();update_ema(model,ema,.999)
        torch.cuda.synchronize(device)
        last_complete.update(step=step,epoch=epoch,offset=offset)
        log.write(json.dumps(dict(step=step,reconstruction=reconstruction_value,
            physical=float(phys.detach()),components={k:float(v.detach()) for k,v in terms.items()},
            total_loss=total_loss,
            preclip_grad_norm=float(preclip_grad_norm.detach()),clipping_activated=clipping_activated,
            data_sha256=batch[3],indices_sha256=hashlib.sha256(ix.tobytes()).hexdigest(),
            timestep_sha256=hashlib.sha256(times.cpu().numpy().tobytes()).hexdigest(),
            learning_rate=float(opt.param_groups[0]['lr']),physics_micro_indices=micro_indices,
            physics_token_predictions=token_predictions,physics_diffusion_network_calls=network_calls,
            gradient_diagnostics=diagnostics,elapsed=time.time()-t0,
            update_seconds=time.time()-update_t0,
            peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20))+'\n')
        if step%50==0:print(f'c={a.c} step={step} elapsed={time.time()-t0:.1f}',flush=True)
        if step in (C_STEPS if a.generated_physics else STEPS):
            torch.save(dict(mardm=compact_state(model),ema_mardm=compact_state(ema),
                opt_mardm=opt.state_dict(),scheduler=sched.state_dict(),total_it=step,
                epoch=epoch,offset=offset,rng_python=random.getstate(),rng_numpy=np.random.get_state(),
                rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all()),a.out/f'step_{step:04d}.pt')
            model.eval()
            if a.generated_physics:
                for weight_name,evaluated in (('raw',model),('ema',ema)):
                    eval_out=a.out/'nine_prompt'/weight_name;eval_out.mkdir(parents=True,exist_ok=True)
                    samples=generate(evaluated,ae,prior,mean,std,step,device,eval_out)
                    write_json(eval_out/f'metrics_{step:04d}.json',samples)
                model.train();model.clip_model.eval()
            else:
                audits=grad_audit(model,ae,post,val,mean,std,a.c,step,device)
                write_json(a.out/f'grad_{step:04d}.json',audits)
                samples=generate(model,ae,prior,mean,std,step,device,a.out)
                write_json(a.out/f'metrics_{step:04d}.json',samples)
            print(f'completed checkpoint and evaluation {step}',flush=True)
if __name__=='__main__':main()
