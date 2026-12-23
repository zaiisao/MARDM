"""Matched native PhysMARD training, with isolated RNG streams and milestone audits."""
import argparse, csv, hashlib, json, os, random, time
from pathlib import Path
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
from panel import levels

DATA=Path('/tmp/physmard-gradient-audit/data/HumanML3D')
AE=Path(os.environ.get('INTRINSIC_AE_CHECKPOINT','/home/sogang/.tmp/intrinsic-physics-overnight/ae/ae_step10000.pt'))
NORM=Path(__file__).resolve().parents[1]/'motion67_ae/results/intrinsic/normalizer.npz'
POST='/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt'
PRIOR='/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt'
STEPS=(100,250,500,1000,2000,5000)
PROMPTS=['a person walks forward','a person runs forward','a person walks in a circle',
         'a person stands and waves their arms','a person jumps in place',
         'a person dances and steps side to side','a person walks backwards',
         'a person slides sideways along the floor']
LENGTHS=[120,100,140,100,80,140,120,100]
PROMPTS_32=PROMPTS+[
 'a person walks slowly forward','a person walks quickly forward','a person jogs forward then stops',
 'a person runs in place','a person walks in a circle to the left','a person walks in a circle to the right',
 'a person turns around and walks away','a person walks backward slowly','a person walks sideways to the left',
 'a person walks sideways to the right','a person takes two steps then stands still','a person stands still and raises both arms',
 'a person waves one hand while standing','a person bends forward and straightens up','a person crouches down and stands up',
 'a person kneels and gets back up','a person jumps once and lands','a person hops forward repeatedly',
 'a person takes a long stride forward','a person marches in place','a person dances with large steps',
 'a person dances with small steps','a person steps left and right','a person kicks one leg forward'
]
LENGTHS_32=(LENGTHS+[100,100,120,100,140,140,120,120,100,100,80,100,100,100,100,120,
 80,120,100,100,140,140,120,100])

def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)

def write_json(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def digest_state(model):
    h=hashlib.sha256()
    for n,p in model.named_parameters():
        if p.requires_grad:
            h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def compact_state(model):
    return {k:v for k,v in model.state_dict().items() if not k.startswith('clip_model.')}

def dataset(split,mean,std):
    return Text2MotionDataset(mean,std,str(DATA/(split+'.txt')),'t2m',
        str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)

def batch_at(ds,indices,random_seed,device):
    seed(random_seed)
    captions,motion,lengths=default_collate([ds[int(i)] for i in indices])
    h=hashlib.sha256(motion.numpy().tobytes())
    h.update(lengths.numpy().tobytes());h.update(json.dumps(captions).encode())
    return captions,motion.float().to(device),lengths.long().to(device),h.hexdigest()

def encode_intrinsic(motion,lengths,norm,device,native_mean,native_std):
    # Decode normalized HumanML3D native RIC, crop before candidate.encode, then
    # apply the 2-level intrinsic normalizer and frozen AE. Preserve original
    # AE latent scaling (none in the historical direct-z0 path).
    from candidate import encode
    from panel import levels
    mean,std=native_mean,native_std
    out=[];lens=[]
    intrinsic_mean,intrinsic_std=norm['mean'],norm['std']
    native_mean=np.asarray(torch.as_tensor(native_mean).detach().cpu().numpy(),dtype=np.float64)
    native_std=np.asarray(torch.as_tensor(native_std).detach().cpu().numpy(),dtype=np.float64)
    raw=motion.detach().cpu().numpy().astype(np.float64)*native_std.reshape(1,1,-1)+native_mean.reshape(1,1,-1)
    for i,n0 in enumerate(lengths.detach().cpu().tolist()):
        n=max(1,min(int(n0),raw.shape[1]))
        # Data padding is not motion. Only valid frames are passed to the
        # representation. Pad encoded codes to the batch maximum afterward.
        code=encode(raw[i,:n].astype(np.float64))
        # Terminal statistics belong to this clip's actual last frame.
        code=(code-levels(intrinsic_mean,n))/levels(intrinsic_std,n)
        out.append(torch.as_tensor(code,device=device,dtype=torch.float32));lens.append(n)
    maxf=max(x.shape[0] for x in out); batch=torch.zeros(len(out),maxf,67,device=device)
    for i,x in enumerate(out): batch[i,:len(x)]=x
    return batch,torch.as_tensor(lens,device=device)

def physical_nll_world(decoded,lengths,geometry,states,observation_likelihood,posterior_variance,c_pidm):
    # World-space parity adapter for models.physical_likelihood.physical_nll.
    from models.foot_contact.geometry import (FootState, foot_measurements, support_indices,
        classify_contact_transitions, STICK, horizontal_support_velocities)
    from models.physical_likelihood import gaussian_nll
    batch,frames=decoded.shape[:2]
    lengths=torch.as_tensor(lengths,device=decoded.device)
    valid=(torch.arange(frames,device=decoded.device)<lengths[:,None])[:,None,:].expand(-1,2,-1)
    states=states[...,:frames]
    ankle=decoded[:,:,[7,8]].transpose(1,2);toe=decoded[:,:,[10,11]].transpose(1,2)
    ankle=torch.where(valid[...,None],ankle,0.)
    unit=torch.zeros_like(ankle);unit[...,0]=1
    toe=torch.where(valid[...,None],toe,ankle+unit)
    geometry=geometry.reshape(batch*2,6); ankle=ankle.reshape(batch*2,frames,3);toe=toe.reshape(batch*2,frames,3)
    points,pitch,flat_pitch=foot_measurements(ankle,toe,geometry)
    points=points.reshape(batch,2,frames,3,3);pitch=pitch.squeeze(-1).reshape(batch,2,frames);flat_pitch=flat_pitch.reshape(batch,2,1)
    ids=support_indices(states);support=points.gather(3,ids[...,None,None].expand(-1,-1,-1,1,3)).squeeze(3)
    scales=observation_likelihood.scales(); hs=torch.as_tensor(scales['contact_height_sd'],device=decoded.device).detach();ps=torch.as_tensor(scales['flat_pitch_sd'],device=decoded.device).detach();vs=torch.as_tensor(scales['stick_speed_sd'],device=decoded.device).detach();var=torch.sqrt(posterior_variance/c_pidm)
    grounded=states!=FootState.AIRBORNE; flat=(states==FootState.FLAT_STICKING)|(states==FootState.FLAT_SLIDING)
    height=gaussian_nll(support[...,1],hs,valid&grounded,var)
    pitch_nll=gaussian_nll(pitch-flat_pitch,ps,valid&flat,var)
    penetration=gaussian_nll((-points[...,1].amin(-1)).relu(),hs,valid,var)
    velocities=horizontal_support_velocities(points);dst=ids[:,:,1:]
    velocity=velocities.gather(3,dst[...,None,None].expand(-1,-1,-1,1,2)).squeeze(3)
    sticking=classify_contact_transitions(states[...,:-1],states[...,1:])==STICK
    velocity_nll=gaussian_nll(velocity,vs,(valid[...,:-1]&valid[...,1:]&sticking)[...,None],var)
    return {'height':height,'pitch':pitch_nll,'velocity':velocity_nll,'penetration':penetration}

def decode_intrinsic(ae,z,mu,sd,lens):
    from candidate import world
    from panel import levels
    # z [R*B,D,L]; denormalize per valid frame, constrained native world joints.
    b,d,l=len(lens),z.shape[1],z.shape[2]
    lens_cpu=torch.as_tensor(lens).detach().cpu().tolist()
    mu=np.asarray(mu);sd=np.asarray(sd)
    dec=ae.decode(z)
    result=[]
    for i in range(len(dec)):
        n=int(lens_cpu[i%b]); m=torch.as_tensor(levels(mu,n),device=z.device,dtype=torch.float64)
        s=torch.as_tensor(levels(sd,n),device=z.device,dtype=torch.float64)
        result.append(world((dec[i,:n].double()*s+m)).to(z.dtype))
    frames=dec.shape[1]
    out=z.new_zeros((len(result),frames,22,3))
    for i,x in enumerate(result):out[i,:len(x)]=x
    return out

def objective(model,ae,post,batch,mean,std,c,random_seed,norm):
    captions,motion,lens,_=batch;device=motion.device
    seed(random_seed)
    b,f=motion.shape[:2]
    diff=model.DiffMLPs.train_diffusion
    times=torch.randint(diff.num_timesteps,(model.diffmlps_batch_mul,b),device=device)
    with torch.no_grad():
        enc,lens_i=encode_intrinsic(motion,lens,norm,device,mean,std)
        lat=ae.encode(enc)
        joints=recover_from_ric(motion*std+mean,22)
        sides=torch.arange(2,device=device).repeat(b)
        text=model.encode_text(captions)
        geom,states=post.sample_posterior(
            joints[:,:,[7,8]].transpose(1,2).reshape(2*b,f,3),
            joints[:,:,[10,11]].transpose(1,2).reshape(2*b,f,3),
            lens.repeat_interleave(2),sides,text.repeat_interleave(2,0))
        geom=geom.reshape(b,12);states=states.reshape(b,2,f)
    recon,pred=model.forward_loss(lat,captions,lens//ae.temporal_stride,geom,states,times,cond_vector=text)
    # Keep the exact tensor returned by forward_loss for gradient diagnostics.
    # A reshaped/transposed view is needed by the decoder, but recon is not
    # connected to that view as an autograd output target.
    r,_,l,d=pred.shape
    decoded=decode_intrinsic(ae,pred.reshape(r*b,l,d).transpose(1,2),norm['mean'],norm['std'],lens)
    variance=torch.exp(torch.as_tensor(diff.posterior_log_variance_clipped,device=device,dtype=torch.float32))
    # Physical likelihood is evaluated directly on actual constrained world
    # joints. Reuse exact native likelihood geometry/component equations.
    terms=physical_nll_world(decoded,lens.repeat(r),geom.repeat(r,1),states.repeat(r,1,1),
                       post.observation_likelihood,variance[times.reshape(-1)],c if c else .0001)
    return recon,terms,times,pred,decoded

def grad_audit(model,ae,post,ds,mean,std,c,step,device,norm):
    params=[p for p in model.parameters() if p.requires_grad]
    rows=[]
    # Four fixed validation batches, mixed native timesteps and matched noise across runs.
    for j in range(4):
        ix=np.random.default_rng(8500+j).choice(len(ds),8,replace=False)
        batch=batch_at(ds,ix,9000+j,device)
        recon,terms,times,pred,decoded=objective(model,ae,post,batch,mean,std,c,19000+j,norm)
        phys=sum(terms.values())
        rg=torch.autograd.grad(recon,params,retain_graph=True,allow_unused=True)
        pg=torch.autograd.grad(phys,params,retain_graph=True,allow_unused=True)
        # Reconstruction NLL is computed directly on the sampled masked-token
        # predictions inside forward_loss. Its returned clean-latent tensor is
        # a separate scatter output, so this gradient is intentionally absent.
        # Physics does flow through that output and the complete frozen decoder.
        gr_lat=torch.autograd.grad(recon,pred,retain_graph=True,allow_unused=True)[0]
        gp_lat=torch.autograd.grad(phys,pred,retain_graph=True,allow_unused=True)[0]
        component_world={}
        for k,v in terms.items():
            g=torch.autograd.grad(v,decoded,retain_graph=True,allow_unused=True)[0] if v.requires_grad else None
            component_world[k]=float(g.detach().norm()) if g is not None else 0.
        timestep_bins=[]
        for lo,hi in ((0,249),(250,499),(500,749),(750,999)):
            sel=(times>=lo)&(times<=hi)
            if sel.any() and gr_lat is not None:
                a=gr_lat[sel];b=gp_lat[sel];na=float(a.norm());nb=float(b.norm())
                timestep_bins.append(dict(low=lo,high=hi,count=int(sel.sum()),
                    reconstruction_latent_gradient_norm=na,physics_latent_gradient_norm=nb,
                    cosine=float((a*b).sum())/(na*nb) if na*nb else None))
        rr=pp=dot=0.
        groups={k:[0.,0.,0.] for k in ('DiffMLPs','MARTransformer','other')}
        for a,b in zip(rg,pg):
            if a is not None:rr+=float(a.detach().square().sum())
            if b is not None:pp+=float(b.detach().square().sum())
            if a is not None and b is not None:dot+=float((a.detach()*b.detach()).sum())
        for (name,_),a,b in zip(((n,p) for n,p in model.named_parameters() if p.requires_grad),rg,pg):
            group='DiffMLPs' if name.startswith('DiffMLPs.') else ('MARTransformer' if name.startswith('MARTransformer.') else 'other')
            if a is not None:groups[group][0]+=float(a.detach().square().sum())
            if b is not None:groups[group][1]+=float(b.detach().square().sum())
            if a is not None and b is not None:groups[group][2]+=float((a.detach()*b.detach()).sum())
        rows.append(dict(batch=j,source_indices=ix.tolist(),batch_sha256=batch[3],
            timesteps=times.cpu().tolist(),reconstruction=float(recon.detach()),
            physical=float(phys.detach()),components={k:float(v.detach()) for k,v in terms.items()},
            reconstruction_gradient_norm=rr**.5,physical_gradient_norm=pp**.5,
            cosine=dot/(rr*pp)**.5 if rr*pp>0 else None,
            predicted_clean_latent_reconstruction_gradient_norm=float(gr_lat.norm()) if gr_lat is not None else None,
            predicted_clean_latent_physics_gradient_norm=float(gp_lat.norm()) if gp_lat is not None else None,
            decoded_world_component_gradient_norms=component_world,
            timestep_bin_gradient_norms=timestep_bins,
            generator_group_gradient_norms={k:dict(reconstruction=v[0]**.5,physics=v[1]**.5,
                cosine=v[2]/(v[0]*v[1])**.5 if v[0]*v[1]>0 else None) for k,v in groups.items()},
            physical_gradient_in_training=bool(c),diagnostic_c_pidm=c or .0001))
        del rg,pg,recon,terms,phys
    return rows

@torch.no_grad()
def generate(model,ae,prior,mean,std,step,device,out):
    import candidate
    from candidate import world as intrinsic_world
    from models.foot_contact.geometry import (foot_measurements,support_indices,
        classify_contact_transitions,STICK,SLIDE)
    import chain as intrinsic_chain, fixed_lengths
    norm=np.load(NORM); allrows=[]
    for panel_name,prompts,lengths,seed_offset in [('historical8',PROMPTS,LENGTHS,0),
            ('expanded32',PROMPTS_32,LENGTHS_32,1000)]:
        seed(40000+seed_offset)
        lens=torch.tensor(lengths,device=device); text=model.encode_text(prompts)
        geom,states=prior.sample_prior(text,lens,int(lens.max()))
        seed(41000+seed_offset)
        z=model.generate(prompts,lens//4,18,1.,geometry=geom,contact_states=states)
        decoded=ae.decode(z)
        world=torch.zeros(len(lengths),decoded.shape[1],22,3,device=device); rows=[]
        for i,n in enumerate(lengths):
            intrinsic=decoded[i,:n].double()
            im=torch.as_tensor(levels(norm['mean'],n),device=device,dtype=torch.float64)
            is_=torch.as_tensor(levels(norm['std'],n),device=device,dtype=torch.float64)
            code=intrinsic*is_+im; w=intrinsic_world(code); world[i,:n]=w
            st=states[i,:,:n]
            pts,_,_=foot_measurements(w[:,[7,8]].transpose(0,1),w[:,[10,11]].transpose(0,1),geom[i].reshape(2,6))
            ix=support_indices(st[:,1:])[...,None,None].expand(-1,-1,1,3)
            vel=(pts[:,1:].gather(2,ix)-pts[:,:-1].gather(2,ix)).squeeze(2)*20
            cls=classify_contact_transitions(st[:,:-1],st[:,1:]); stick=cls==STICK; sliding=cls==SLIDE
            swing=(st[:,:-1]==0)&(st[:,1:]==0); jointvel=torch.diff(w,dim=0)*20
            footvel=jointvel[:,[7,8]].transpose(0,1)
            # Contiguous STICK displacement intervals, separately per foot.
            displacements=[]
            for f in range(2):
                q=stick[f].detach().cpu().numpy(); ix0=np.flatnonzero(q)
                if len(ix0):
                    starts=np.r_[0,np.flatnonzero(np.diff(ix0)>1)+1]
                    for z0,z1 in zip(starts,np.r_[starts[1:],len(ix0)]):
                        edges=ix0[z0:z1]
                        if len(edges)>=2:
                            displacements.append(float((pts[f,edges[-1]+1,[0,2]]-pts[f,edges[0],[0,2]]).norm()*100))
            root0, pads, direction, hints, _=intrinsic_chain.unpack(code,candidate.CONFIG)
            L=code.new_tensor([0.,*fixed_lengths.LENGTHS]);ankles,vec,radii=intrinsic_chain.endpoints(pads,direction,L,candidate.CONFIG)
            uncapped=pads-intrinsic_chain.anchor(vec,candidate.CONFIG)
            excess=(torch.linalg.vector_norm(uncapped[:,1]-uncapped[:,0],dim=-1)-radii.sum()).clamp_min(0)
            pref=intrinsic_chain.preferred(root0,hints,L,candidate.CONFIG,n)
            shift=torch.linalg.vector_norm(w[:,0]-pref,dim=-1)
            bl=torch.stack([torch.linalg.vector_norm(w[:,j]-w[:,fixed_lengths.PARENT[j]],dim=-1) for j in range(1,22)])
            penetration=(-pts[...,1].amin(-1)).relu()
            rows.append(dict(panel=panel_name,prompt=prompts[i],length=n,
                sticking_speed_cm_s=float(vel[stick][:,[0,2]].norm(dim=-1).mean()*100) if stick.any() else None,
                sticking_speed_rms_cm_s=float(vel[stick][:,[0,2]].norm(dim=-1).square().mean().sqrt()*100) if stick.any() else None,
                sticking_edges=int(stick.sum()),sliding_edges=int(sliding.sum()),
                sustained_stick_displacement_cm=float(np.mean(displacements)) if displacements else None,
                planted_jitter_cm_s=float((vel[stick]-vel[stick].mean(0)).square().mean().sqrt()*100) if stick.any() else None,
                penetration_mean_cm=float(penetration.mean()*100),penetration_peak_cm=float(penetration.max()*100),
                clearance_air_cm=float(pts[:,1:,:,1][swing].mean()*100) if swing.any() else None,
                root_displacement_m=float((w[-1,0,[0,2]]-w[0,0,[0,2]]).norm()),
                root_travel_m=float(jointvel[:,0,[0,2]].norm(dim=-1).sum()/20),
                root_speed_m_s=float(jointvel[:,0,[0,2]].norm(dim=-1).mean()),
                whole_body_speed_m_s=float(jointvel.norm(dim=-1).mean()),
                upper_body_speed_m_s=float(jointvel[:,12:].norm(dim=-1).mean()),
                swing_speed_m_s=float(footvel[swing].norm(dim=-1).mean()) if swing.any() else None,
                swing_height_cm=float(pts[:,1:,:,1][swing].mean()*100) if swing.any() else None,
                max_bone_deviation_mm=float((bl-L[1:,None]).abs().max()*1000),
                reach_active_frames=int((shift>1e-6).sum()),max_reach_correction_mm=float(shift.max()*1000),
                ankle_span_cap_frames=int((excess>1e-9).sum()),max_uncapped_span_excess_mm=float(excess.max()*1000)))
        np.savez_compressed(out/f'generated_{panel_name}_{step:04d}.npz',world=world.cpu().numpy(),
                            states=states.cpu().numpy(),geometry=geom.cpu().numpy(),lengths=lengths)
        allrows.extend(rows)
        write_json(out/f'metrics_{panel_name}_{step:04d}.json',rows)
    return allrows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--c',type=float,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--resume',type=Path);ap.add_argument('--device',default='cuda:0');ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--stop-after',type=int,default=5000)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    device=torch.device(a.device);torch.cuda.set_device(device);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    seed(3407)
    mean_np=np.load(DATA/'Mean.npy').astype('float32');std_np=np.load(DATA/'Std.npy').astype('float32')
    train=dataset('train',mean_np,std_np);val=dataset('val',mean_np,std_np)
    mean=torch.tensor(mean_np,device=device);std=torch.tensor(std_np,device=device)
    seed(3407)
    norm_np=np.load(NORM)
    ae=AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE,map_location='cpu',weights_only=False)['model'],strict=True)
    ae.to(device).eval().requires_grad_(False)
    post=ContactModel();post.load_state_dict(torch.load(POST,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    post.to(device).eval().requires_grad_(False)
    prior=ContactModel();prior.load_state_dict(torch.load(PRIOR,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    prior.to(device).eval().requires_grad_(False)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',
        temporal_stride=ae.temporal_stride,contact_model=post).to(device)
    import copy
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,betas=(.9,.99),weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=[50000],gamma=.1)
    init_hash=digest_state(model)
    write_json(a.out/'config.json',dict(c_pidm=a.c,seed=3407,batch_size=a.batch_size,
        lr=2e-4,betas=[.9,.99],weight_decay=1e-5,warmup=2000,ema=.9999,
        init_sha256=init_hash,train_size=len(train),val_size=len(val),ae=str(AE),normalizer=str(NORM),posterior=POST,
        prior=PRIOR,device=str(device),steps=5000,checkpoint_steps=STEPS,
        control_diagnostic_c=.0001,training_rng='per-step data and forward seeds; native losses',
        historical_source_commit='96993b5',integration_base='8aa2e1f'))
    order=None;epoch=0;offset=0;start=0;t0=time.time()
    if a.resume:
        ck=torch.load(a.resume,map_location='cpu',weights_only=False)
        for module,key in ((model,'mardm'),(ema,'ema_mardm')):
            missing,unexpected=module.load_state_dict(ck[key],strict=False)
            assert not unexpected and all(n.startswith('clip_model.') for n in missing)
        opt.load_state_dict(ck['opt_mardm']);sched.load_state_dict(ck['scheduler'])
        start=ck['total_it'];epoch=ck['epoch'];offset=ck['offset']
        order=np.random.default_rng(3407+epoch-1).permutation(len(train))
        del ck
        model.eval()
        if not (a.out/f'metrics_{start:04d}.json').exists():
            samples=generate(model,ae,prior,mean,std,start,device,a.out)
            write_json(a.out/f'metrics_{start:04d}.json',samples)
        print(f'resumed from {start}',flush=True)
    with (a.out/'training.jsonl').open('a' if a.resume else 'w',buffering=1) as log:
      for step in range(start+1,a.stop_after+1):
        if order is None or offset+a.batch_size>len(train):
            order=np.random.default_rng(3407+epoch).permutation(len(train));epoch+=1;offset=0
        ix=order[offset:offset+a.batch_size];offset+=a.batch_size
        batch=batch_at(train,ix,100000+step,device)
        model.train();model.clip_model.eval()
        for group in opt.param_groups:group['lr']=2e-4*min(1.,(step+1)/2001)
        opt.zero_grad(set_to_none=True)
        recon,terms,times,pred,decoded=objective(model,ae,post,batch,mean,std,a.c,200000+step,norm_np)
        phys=sum(terms.values());loss=recon+phys if a.c else recon
        if not torch.isfinite(loss):raise RuntimeError(f'nonfinite loss at {step}')
        try:
            loss.backward()
        except Exception as exc:
            # Last valid milestone contains model/optimizer/scheduler/offset.
            # Save the exact failing batch and intermediate tensors for replay.
            torch.save(dict(step=step,indices=ix.copy(),batch_motion=batch[1].detach().cpu(),
                lengths=batch[2].detach().cpu(),batch_sha256=batch[3],timesteps=times.detach().cpu(),
                prediction=pred.detach().cpu(),decoded_world=decoded.detach().cpu(),
                reconstruction=float(recon.detach()),physical=float(phys.detach()),
                components={k:float(v.detach()) for k,v in terms.items()},
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),
                a.out/f'failure_snapshot_{step:04d}.pt')
            write_json(a.out/f'failure_{step:04d}.json',dict(type=type(exc).__name__,message=str(exc),
                step=step,batch_sha256=batch[3],indices_sha256=hashlib.sha256(ix.tobytes()).hexdigest(),
                timestep_sha256=hashlib.sha256(times.cpu().numpy().tobytes()).hexdigest(),
                last_valid_checkpoint=str(a.out/f'step_{max(s for s in STEPS if s < step):04d}.pt')))
            raise
        opt.step();sched.step();update_ema(model,ema,.9999)
        log.write(json.dumps(dict(step=step,reconstruction=float(recon.detach()),
            physical=float(phys.detach()),components={k:float(v.detach()) for k,v in terms.items()},
            data_sha256=batch[3],indices_sha256=hashlib.sha256(ix.tobytes()).hexdigest(),
            timestep_sha256=hashlib.sha256(times.cpu().numpy().tobytes()).hexdigest(),
            elapsed=time.time()-t0))+'\n')
        if step%50==0:print(f'c={a.c} step={step} elapsed={time.time()-t0:.1f}',flush=True)
        if step in STEPS:
            torch.save(dict(mardm=compact_state(model),ema_mardm=compact_state(ema),
                opt_mardm=opt.state_dict(),scheduler=sched.state_dict(),total_it=step,
                epoch=epoch,offset=offset),a.out/f'step_{step:04d}.pt')
            model.eval()
            try:
                audits=grad_audit(model,ae,post,val,mean,std,a.c,step,device,norm_np)
                write_json(a.out/f'grad_{step:04d}.json',audits)
            except Exception as exc:
                # Preserve training and the raw checkpoint if a diagnostic-only
                # gradient query fails. The exact exception remains reviewable.
                write_json(a.out/f'grad_failure_{step:04d}.json',
                           dict(type=type(exc).__name__,message=str(exc)))
            samples=generate(model,ae,prior,mean,std,step,device,a.out)
            write_json(a.out/f'metrics_{step:04d}.json',samples)
            print(f'completed checkpoint and evaluation {step}',flush=True)
if __name__=='__main__':main()
