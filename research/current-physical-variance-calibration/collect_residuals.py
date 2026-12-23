import csv, json, math, random, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path('/home/sogang/jaehoon/MARDM-fix/MARDM')
sys.path.insert(0, str(ROOT))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from models.foot_contact.geometry import FootState, STICK, classify_contact_transitions, foot_measurements, horizontal_support_velocities, support_indices
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric

OUT = Path(__file__).resolve().parent / 'results'
DATA = Path('/tmp/physmard-gradient-audit/data/HumanML3D')
AE_CKPT = '/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar'
POST_CKPT = '/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt'
SNAP = Path('/tmp/pidm-paired-audit/pidm/snapshots')
DEVICE = torch.device('cuda:3')
SEED = 20261223
N = 64
COMP = ('height','pitch','penetration','velocity')
SCALE_KEY = {'height':'contact_height_sd','pitch':'flat_pitch_sd','penetration':'contact_height_sd','velocity':'stick_speed_sd'}

def family(mid): return mid[1:] if mid.startswith('M') else mid

def residuals(decoded, lengths, mean, std, geom, states):
    n, frames, _ = decoded.shape
    valid = (torch.arange(frames, device=decoded.device)[None, None, :] < lengths[:, None, None]).expand(-1,2,-1)
    joints = recover_from_ric(decoded.float() * std + mean, 22)
    ankle = joints[:, :, [7,8]].transpose(1,2)
    toe = joints[:, :, [10,11]].transpose(1,2)
    ankle = torch.where(valid[...,None], ankle, 0.0)
    unit = torch.zeros_like(ankle); unit[...,0] = 1
    toe = torch.where(valid[...,None], toe, ankle + unit)
    points, pitch, flat_pitch = foot_measurements(ankle.reshape(n*2,frames,3), toe.reshape(n*2,frames,3), geom.reshape(n*2,6))
    points = points.reshape(n,2,frames,3,3)
    pitch = pitch.squeeze(-1).reshape(n,2,frames)
    flat_pitch = flat_pitch.reshape(n,2,1)
    sid = support_indices(states)
    support = points.gather(3,sid[...,None,None].expand(-1,-1,-1,1,3)).squeeze(3)
    height = support[...,1]
    pitch = pitch-flat_pitch
    penetration = (-points[...,1].amin(-1)).relu()
    vel = horizontal_support_velocities(points)
    dst = sid[:,:,1:]
    vel = vel.gather(3,dst[...,None,None].expand(-1,-1,-1,1,2)).squeeze(3)
    stick = classify_contact_transitions(states[...,:-1],states[...,1:]) == STICK
    masks = {
      'height': valid & (states != FootState.AIRBORNE),
      'pitch': valid & ((states == FootState.FLAT_STICKING)|(states == FootState.FLAT_SLIDING)),
      'penetration': valid,
      'velocity': (valid[...,:-1]&valid[...,1:]&stick)[...,None].expand_as(vel),
    }
    vals = {'height':height[...,None], 'pitch':pitch[...,None], 'penetration':penetration[...,None], 'velocity':vel}
    return {k: vals[k][masks[k]].reshape(-1,1) if k!='velocity' else vals[k][masks[k]].reshape(-1,2) for k in COMP}

def model_residual(x, lengths, mean, std, geom, states):
    return residuals(x, lengths, mean, std, geom, states)

def load_data(ae, model, post, split):
    mn=np.load(DATA/'Mean.npy').astype('float32'); sd=np.load(DATA/'Std.npy').astype('float32')
    ids=(DATA/f'{split}.txt').read_text().splitlines()
    # The split file is source-family disjoint from the other split; retain a deterministic 64-family panel.
    chosen=[]; seen=set()
    for i,mid in enumerate(ids):
        f=family(mid)
        if f not in seen: chosen.append(i); seen.add(f)
        if len(chosen)==N: break
    ds=Text2MotionDataset(mn,sd,str(DATA/f'{split}.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
    loader=DataLoader(Subset(ds,chosen),batch_size=64,shuffle=False,num_workers=0)
    mean=torch.tensor(mn,device=DEVICE); std=torch.tensor(sd,device=DEVICE)
    out=[]
    with torch.no_grad():
      for captions,motion,lengths in loader:
        motion=motion.to(DEVICE).float(); lengths=lengths.to(DEVICE).long(); b,f=motion.shape[:2]
        lat=ae.encode(motion)
        text=model.encode_text(captions)
        joints=recover_from_ric(motion*std+mean,22)
        sides=torch.arange(2,device=DEVICE).repeat(b)
        ankle=joints[:,:,[7,8]].transpose(1,2).reshape(b*2,f,3)
        toe=joints[:,:,[10,11]].transpose(1,2).reshape(b*2,f,3)
        geom,states=post.sample_posterior(ankle,toe,lengths.repeat_interleave(2),sides,text.repeat_interleave(2,0))
        geom=geom.reshape(b,2,6); states=states.reshape(b,2,f)
        ref=model_residual(motion,lengths,mean,std,geom,states)
        mids=ids[:0]
        out.append((captions,motion,lengths,lat,geom,states,ref))
    return out,mean,std

def main():
    torch.backends.cuda.matmul.allow_tf32=True
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    OUT.mkdir(parents=True,exist_ok=True)
    mn=np.load(DATA/'Mean.npy').astype('float32'); sd=np.load(DATA/'Std.npy').astype('float32')
    ae=AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE_CKPT,map_location='cpu',weights_only=False)['ae'],strict=True)
    ae.to(DEVICE).eval().requires_grad_(False)
    post=ContactModel(); post.load_state_dict(torch.load(POST_CKPT,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    post.to(DEVICE).eval().requires_grad_(False)
    model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',temporal_stride=ae.temporal_stride,contact_model=post).to(DEVICE)
    model.eval()
    panels={s:load_data(ae,model,post,s) for s in ('train','val')}
    overlap={family(x) for x in (DATA/'train.txt').read_text().splitlines()} & {family(x) for x in (DATA/'val.txt').read_text().splitlines()}
    assert not overlap
    mean,std=panels['train'][1],panels['train'][2]
    scale=post.observation_likelihood.scales()
    base={k:float(scale[SCALE_KEY[k]]) for k in COMP}
    records=[]
    checkpoints=(0,20,100)
    replicas=model.diffmlps_batch_mul
    for step in checkpoints:
      state=torch.load(SNAP/f'update_{step:04d}.pt',map_location='cpu',weights_only=True)
      missing,unexpected=model.load_state_dict(state,strict=False)
      assert not unexpected and all(k.startswith('clip_model.') for k in missing),(missing,unexpected)
      for split,(batches,_,_) in panels.items():
       for bi,(caps,motion,lens,lat,geom,states,ref) in enumerate(batches):
        for t in range(50):
         seed=SEED+1000*(0 if split=='train' else 1)+t
         torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
         ts=torch.full((replicas,len(lens)),t,device=DEVICE,dtype=torch.long)
         with torch.no_grad():
          _,pred=model.forward_loss(lat,caps,lens//ae.temporal_stride,geom.reshape(len(lens),-1),states,ts)
          decoded=ae.decode(pred.reshape(replicas*len(lens),pred.shape[2],pred.shape[3]).transpose(1,2))
          ln=lens.repeat(replicas); gg=geom.repeat(replicas,1,1).reshape(replicas*len(lens),-1); ss=states.repeat(replicas,1,1)
          hat=model_residual(decoded,ln,mean,std,gg,ss)
          for c in COMP:
           # Paired clean reference and prediction residuals. Each is an active scalar observation.
           r=ref[c].detach().cpu().numpy().astype('float64')
           h=hat[c].detach().cpu().numpy().astype('float64')
           # reference is repeated in replica-major order exactly like MARDM predictions
           r=np.tile(r,(replicas,1)) if r.ndim==2 else np.tile(r,replicas).reshape(-1,1)
           if c=='velocity' and r.shape[0]!=h.shape[0]:
            # Valid transition masks can differ only by sequence padding; repeat row groups in replica order.
            r=np.concatenate([ref[c].detach().cpu().numpy() for _ in range(replicas)],axis=0).astype('float64')
           records.append((step,split,t,c,r,h))
        print(f'collected update={step} split={split} batch={bi+1}/{len(batches)}',flush=True)
    np.savez_compressed(OUT/'paired_residuals.npz', **{f'{s}_{sp}_{t}_{c}_{side}':arr for s,sp,t,c,r,h in records for side,arr in (('r',r),('h',h))})
    meta={'seed':SEED,'n_families_per_split':N,'replicas':replicas,'timesteps':50,'checkpoints':checkpoints,'device':torch.cuda.get_device_name(DEVICE),'train_val_source_family_overlap':len(overlap),'base_sd':base,'posterior_log_variance_clipped':np.asarray(model.DiffMLPs.train_diffusion.posterior_log_variance_clipped).tolist(),'data':str(DATA),'ae':AE_CKPT,'posterior':POST_CKPT,'checkpoint_dir':str(SNAP)}
    (OUT/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('saved paired_residuals.npz',flush=True)

if __name__=='__main__': main()
