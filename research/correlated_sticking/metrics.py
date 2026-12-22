"""Episode excursions and scale-separated diagnostics on fixed prescribed states."""
import numpy as np
import torch
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,classify_contact_transitions,STICK
from models.correlated_sticking import episode_groups
from verification.direct_consolidation.archived_metrics import metrics as original_metrics

def extended_metrics(world,geom,states,sc):
    row=original_metrics(world,geom,states,sc)
    pts=support_point_positions(world[:,[7,8]].transpose(0,1),world[:,[10,11]].transpose(0,1),geom.reshape(2,6))
    ix=support_indices(states[:,1:])
    vel=(pts[:,1:].gather(2,ix[...,None,None].expand(-1,-1,1,3))-
         pts[:,:-1].gather(2,ix[...,None,None].expand(-1,-1,1,3))).squeeze(2)[...,[0,2]]*20
    stick=classify_contact_transitions(states[:,:-1],states[:,1:])==STICK
    row['stick_velocity_rms_cm_s']=float(vel[stick].square().sum(-1).mean().sqrt()*100) if stick.any() else None
    groups=episode_groups(stick[None])
    episodes=[]
    for n,entries in groups.items():
        for _,foot,start in entries:
            ixp=int(support_indices(states[:,start+1])[foot])
            x=pts[foot,start:start+n+1,ixp][:,[0,2]].detach().cpu().numpy()*100
            # Centered 5-frame boxcar with replicated boundary samples.
            smooth=np.stack([np.convolve(np.pad(x[:,k],(2,2),mode='edge'),np.ones(5)/5,mode='valid') for k in range(2)],axis=-1)
            peak=np.linalg.norm(x-x[0],axis=-1).max()
            low=np.linalg.norm(smooth-smooth[0],axis=-1).max()
            jitter=np.sqrt(np.mean(np.sum((x-smooth)**2,axis=-1)))
            end=np.linalg.norm(x[-1]-x[0])
            episodes.append((peak,low,jitter,n*.05,max(0.,peak-end)))
    keys=('stick_excursion_cm','stick_lowpass_excursion_cm','stick_jitter_rms_cm',
          'stick_episode_duration_s','stick_return_distance_cm')
    for i,k in enumerate(keys):row[k]=float(np.mean([e[i] for e in episodes])) if episodes else None
    row['stick_excursion_max_cm']=float(max(e[0] for e in episodes)) if episodes else None
    row['stick_episode_count']=len(episodes)
    return row

EXTRA=('stick_velocity_rms_cm_s','stick_excursion_cm','stick_lowpass_excursion_cm',
       'stick_jitter_rms_cm','stick_episode_duration_s','stick_return_distance_cm','stick_excursion_max_cm')

def compare_extra(base,current,source_filter=None):
    a={r['source']:r for r in base if r['mode']=='correct'}
    b={r['source']:r for r in current if r['mode']=='correct'}
    result={}
    for key in EXTRA:
        ids=[s for s in a if s in b and (source_filter is None or s in source_filter)
             and a[s].get(key) is not None and b[s].get(key) is not None]
        if not ids:continue
        x=np.array([a[s][key] for s in ids]);y=np.array([b[s][key] for s in ids])
        rng=np.random.default_rng(91019);ix=rng.integers(len(x),size=(10000,len(x)))
        result[key]=dict(n=len(x),baseline=float(x.mean()),current=float(y.mean()),
          difference=float((y-x).mean()),ci95=np.quantile((y-x)[ix].mean(1),[.025,.975]).tolist())
    return result
