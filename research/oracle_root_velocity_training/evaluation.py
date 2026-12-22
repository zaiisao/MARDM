"""Matched native generation and explicitly post-hoc root substitution."""
import gzip,json
from pathlib import Path
import numpy as np
import torch
from models.derived_nll import derived_nll
from models.foot_contact.semantics import STICK
from research.oracle_root_velocity.probe import components,mean_energy
from research.correlated_sticking.metrics import extended_metrics
from research.canonical_corrected_training.evaluate import plans,direction,slide_direction
from research.canonical_physics_continuation.evaluate import PANEL,ARCHIVE
from research.upstream_aligned_continuation.run import CACHE,DATA
from utils.motion_process import recover_from_ric

def episode_stats(p):
    mask=p['stick'][0].cpu().numpy()
    u=p['u'][0].cpu().numpy()
    vals=[]
    for foot in range(2):
        changes=np.diff(np.pad(mask[foot].astype(np.int8),(1,1)))
        for lo,hi in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
            x=np.concatenate([np.zeros((1,2)),np.cumsum(u[foot,lo:hi]*.05,axis=0)])
            sm=np.stack([np.convolve(np.pad(x[:,k],(2,2),mode='edge'),np.ones(5)/5,'valid') for k in range(2)],-1)
            peak=np.linalg.norm(x,axis=-1).max()
            end=np.linalg.norm(x[-1])
            pair=np.linalg.norm(x[:,None]-x[None,:],axis=-1).max()
            vals.append([peak,np.sqrt(np.mean(np.sum(x*x,axis=-1))),pair,end,max(0.,peak-end),
                         np.sqrt(np.mean(np.sum((x-sm)**2,axis=-1)))])
    keys=('stick_peak_cm','stick_excursion_rms_cm','stick_pairwise_cm','stick_endpoint_cm',
          'stick_temporary_return_cm','stick_jitter_rms_cm')
    return {k:float(np.mean(vals,axis=0)[i]*100) if vals else None for i,k in enumerate(keys)}

def measure(world,reference,g,states,sc):
    L=len(world);lens=torch.tensor([L],device=world.device)
    p=components(world[None],g.reshape(1,12),states[None],lens)
    gt=components(reference[None],g.reshape(1,12),states[None],lens)
    row=extended_metrics(world,g,states,sc)
    mask=p['stick']
    def val(x):
        return float(x[mask].norm(dim=-1).mean()*100) if mask.any() else None
    row.update(oracle_stick_cm_s=val(gt['vr']+p['vf']),
        root_velocity_error_cm_s=float(mean_energy(p['vr']-gt['vr'],p['edge']).sqrt()*100),
        relative_velocity_error_cm_s=float(mean_energy(p['vf']-gt['vf'],mask).sqrt()*100) if mask.any() else None,
        **episode_stats(p))
    return row

@torch.no_grad()
def evaluate(s,semantic,dest,store,val):
    dest=Path(dest);store=Path(store);store.mkdir(parents=True,exist_ok=True)
    rows=json.loads(PANEL.read_text())['rows']
    sc={k:float(v) for k,v in s.teacher.scales().items()}
    result=[];trainproxy=[];alignment=[];m=s.m;was=m.training;m.eval()
    with torch.random.fork_rng(devices=[s.d.index]):
        for start in range(0,len(rows),4):
            batch=rows[start:start+4]
            with np.load(ARCHIVE/f'step_02000_{start:03d}.npz') as ar:
                lens=torch.as_tensor(ar['lengths'],device=s.d).long()
                states=torch.as_tensor(ar['states'],device=s.d).long()
            l=lens//4;g=s.teacher.smpl_mean.reshape(1,12).expand(len(batch),-1)
            raw=torch.zeros(len(batch),int(lens.max()),67,device=s.d)
            for j,r in enumerate(batch):
                i,_,a,b=r['entry'];L=int(lens[j]);mid=val['motions'][i]['mid']
                assert L==min(b-a,196)//4*4,('duration',r['source'],L,a,b)
                x=np.load(DATA/'new_joint_vecs'/f'{mid}.npy')[a:a+L,:67].astype('float32')
                assert len(x)==L
                raw[j,:L]=torch.from_numpy(x).to(s.d)
            ref=recover_from_ric(raw,22)
            txt=s.emb[[r['entry'][1] for r in batch]].to(s.d,dtype=torch.float32)
            # Fixed teacher-forced draw, independent of native generation RNG.
            torch.manual_seed(92000+start);torch.cuda.manual_seed_all(92000+start)
            z=s.ae.encode((raw-s.mu)/s.sd)
            _,terms=derived_nll(m,z,txt,l,g,states,
                decoder=lambda x:s.ae.decode_for_valid_lengths(x,l),
                mean=s.mu,std=s.sd,scales=s.teacher.scales())
            trainproxy.append(dict(start=start,reconstruction=float(terms['reconstruction']),
                native_mse=float(terms['native_mse'])))
            variants=plans(states,lens);worlds={};scores_by_mode={}
            for mode,plan in variants.items():
                torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
                pri=torch.rand(len(batch),int(l.max()),device=s.d)
                latent=m.generate(txt,l,18,1.,geometry=g,contact_states=plan,initial_priorities=pri)
                dec=s.ae.decode_for_valid_lengths(latent,l)
                world=recover_from_ric(dec*s.sd+s.mu,22);worlds[mode]=world
                scores=torch.nn.functional.cosine_similarity(semantic.encode_motion(dec,lens),
                    semantic.encode_text([r['caption'] for r in batch])).tolist()
                scores_by_mode[mode]=scores
                for j,L in enumerate(lens.tolist()):
                    native=world[j,:L];target=ref[j,:L]
                    # Horizontal translation only; no time warping or pose replacement.
                    shift=target[:,0,:]-native[:,0,:];shift[:,1]=0
                    sub=native+shift[:,None,:]
                    torch.testing.assert_close(sub[:,0,[0,2]],target[:,0,[0,2]],rtol=1e-5,atol=2e-6)
                    torch.testing.assert_close(sub-sub[:,0:1],native-native[:,0:1],rtol=1e-4,atol=3e-6)
                    for kind,w in [('native',native),('oracle_root_substitution',sub)]:
                        met=measure(w,target,g[j],plan[j,:,:L],sc)
                        met.update(source=batch[j]['source'],mode=mode,root_mode=kind,
                            text_cosine=scores[j] if kind=='native' else None)
                        result.append(met)
            for j,L in enumerate(lens.tolist()):
                resp={}
                for mode in ('shifted','side_swapped','slide_swapped'):
                    fn=slide_direction if mode=='slide_swapped' else direction
                    resp[mode]=fn(worlds['correct'][j,:L],worlds[mode][j,:L],g[j],
                                  states[j,:,:L],variants[mode][j,:,:L])
                result.append(dict(source=batch[j]['source'],mode='response',**resp))
            if start==0:
                np.savez_compressed(store/'examples.npz',lengths=lens.cpu().numpy(),
                    states=states.cpu().numpy(),sources=np.array([r['source'] for r in batch]),
                    reference=ref.cpu().numpy(),**{k:v.cpu().numpy() for k,v in worlds.items()})
            alignment.append(dict(start=start,lengths=lens.tolist(),seed=81000+start))
    with gzip.open(dest,'wt') as f:
        json.dump(dict(rows=result,teacher_forced_batches=trainproxy,alignment=alignment,
            cfg=1.,mar=18,ddpm=50,device=str(s.d),
            text_note='Text cosine is native latent alignment; not defined for substituted world motion.'),f,allow_nan=False)
    m.train(was);m.clip_model.eval()
