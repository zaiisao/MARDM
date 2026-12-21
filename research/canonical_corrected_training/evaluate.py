"""Matched native generation, fixed-plan residuals and paired source statistics."""
import gzip,json,math
from pathlib import Path
import numpy as np
import torch
from research.canonical_physics_continuation.evaluate import PANEL,ARCHIVE
from verification.direct_consolidation.archived_metrics import metrics,plans,direction,slide_direction
from models.foot_contact.geometry import support_point_positions,foot_frame,flat_ankle_to_toe_angle
from models.foot_contact.semantics import support_indices,classify_contact_transitions,STICK,SLIDE
from utils.motion_process import recover_from_ric

OUT=Path(__file__).resolve().parent

def residuals(w,g,s,sc):
    a=w[:,[7,8]].transpose(0,1);t=w[:,[10,11]].transpose(0,1)
    pts=support_point_positions(a,t,g.reshape(2,6))
    idx=support_indices(s)
    chosen=pts.gather(2,idx[...,None,None].expand(-1,-1,1,3)).squeeze(2)
    pitch=foot_frame(a,t)[-1][...,0]
    flat=(s==1)|(s==2)
    target=flat_ankle_to_toe_angle(g.reshape(2,6))[:,None]
    ix=idx[:,1:,None,None].expand(-1,-1,1,3)
    vel=(pts[:,1:].gather(2,ix)-pts[:,:-1].gather(2,ix)).squeeze(2)[...,[0,2]]*20
    cls=classify_contact_transitions(s[:,:-1],s[:,1:])
    return dict(air_height=chosen[...,1][s==0],contact_height=chosen[...,1][s!=0],
        flat_pitch=(pitch-target)[flat],other_pitch=pitch[~flat],
        stick_velocity=vel[cls==STICK],slide_velocity=vel[cls==SLIDE],
        free_velocity=vel[(cls!=STICK)&(cls!=SLIDE)],penetration=pts[...,1].min(-1).values)

def target(name,sc):
    return dict(air_height=(sc['air_height_mean'],sc['air_height_sd']),
        contact_height=(0.,sc['contact_height_sd']),flat_pitch=(0.,sc['flat_pitch_sd']),
        other_pitch=(sc['other_pitch_mean'],sc['other_pitch_sd']),
        stick_velocity=(0.,sc['stick_speed_sd']),slide_velocity=(0.,sc['slide_speed_sd']),
        free_velocity=(0.,sc['free_speed_sd'])).get(name)

@torch.no_grad()
def evaluate(m,ae,teacher,emb,mu,sd,semantic,d,dest,store):
    dest=Path(dest);store=Path(store);store.mkdir(parents=True,exist_ok=True)
    rows=json.loads(PANEL.read_text())['rows'];sc={k:float(v) for k,v in teacher.scales().items()}
    result=[];samples={};manifest=[];was=m.training;m.eval()
    with torch.random.fork_rng(devices=[d.index or 0]):
        for start in range(0,len(rows),4):
            batch=rows[start:start+4];path=ARCHIVE/f'step_02000_{start:03d}.npz'
            with np.load(path) as f:
                lens=torch.as_tensor(f['lengths'],device=d).long()
                states=torch.as_tensor(f['states'],device=d).long()
            l=lens//4;g=teacher.smpl_mean.reshape(1,12).expand(len(batch),-1)
            txt=emb[[r['entry'][1] for r in batch]].to(d,dtype=torch.float32)
            variants=plans(states,lens);worlds={}
            for mode,plan in variants.items():
                torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
                pri=torch.rand(len(batch),int(l.max()),device=d)
                z=m.generate(txt,l,18,1.,geometry=g,contact_states=plan,initial_priorities=pri)
                dec=ae.decode_for_valid_lengths(z,l);world=recover_from_ric(dec*sd+mu,22);worlds[mode]=world
                scores=torch.nn.functional.cosine_similarity(semantic.encode_motion(dec,lens),
                    semantic.encode_text([r['caption'] for r in batch])).tolist()
                for j,L in enumerate(lens.tolist()):
                    met=metrics(world[j,:L],g[j],plan[j,:,:L],sc)
                    met.update(source=batch[j]['source'],mode=mode,text_cosine=scores[j])
                    result.append(met)
                    if mode=='correct':
                        vals=residuals(world[j,:L],g[j],plan[j,:,:L],sc)
                        for key,val in vals.items():
                            if val.numel():samples[f'{start+j:03d}_{key}']=val.cpu().numpy()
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
                    **{k:v.cpu().numpy() for k,v in worlds.items()})
            manifest.append(dict(start=start,seed=81000+start,archive=str(path)))
    np.savez_compressed(store/'residuals.npz',**samples)
    with gzip.open(dest,'wt') as f:json.dump(dict(rows=result,inputs=manifest,device=str(d),
        cfg=1.,mar=18,ddpm=50,scales=sc,residual_archive=str(store/'residuals.npz')),f,allow_nan=False)
    m.train(was);m.clip_model.eval()

def compare(base,rows,source_filter=None):
    b={r['source']:r for r in base if r['mode']=='correct'}
    c={r['source']:r for r in rows if r['mode']=='correct'}
    keys=('stick_cm_s','stick_episode_drift_cm','contact_event_f1_100ms','event_error_s',
          'root_travel_m','root_speed_m_s','swing_speed_m_s','body_speed_m_s',
          'penetration_cm','text_cosine')
    out={}
    for key in keys:
        ids=[s for s in b if s in c and (source_filter is None or s in source_filter)
             and b[s].get(key) is not None and c[s].get(key) is not None]
        if not ids:continue
        x=np.array([b[s][key] for s in ids]);y=np.array([c[s][key] for s in ids])
        rng=np.random.default_rng(91019);ix=rng.integers(len(x),size=(10000,len(x)))
        diff=(y-x)[ix].mean(1);den=x[ix].mean(1)
        ratio=np.divide(y[ix].mean(1),den,out=np.full_like(den,np.nan),where=den>1e-12)
        out[key]=dict(n=len(x),baseline=float(x.mean()),current=float(y.mean()),
            difference=float((y-x).mean()),ci95=np.quantile(diff,[.025,.975]).tolist(),
            ratio=float(y.mean()/x.mean()) if x.mean()>1e-12 else None,
            ratio_ci95=np.nanquantile(ratio,[.025,.975]).tolist() if np.isfinite(ratio).any() else None)
    return out

def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)['rows']
