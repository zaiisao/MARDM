"""Geometry metrics ported from the historical matched physical evaluation."""
import numpy as np
import torch
from utils.motion_process import recover_from_ric

def cancellation_and_geometry(physical, rows):
    out=[]
    for i,row in enumerate(rows):
        L=int(row['frames']); joints=recover_from_ric(torch.as_tensor(physical[i,:L]), 22).numpy()
        root=joints[:,0][:,[0,2]]; feet=joints[:,[7,8]][:,:,[0,2]]
        vr=np.diff(root,axis=0)*20
        vf=np.diff(feet,axis=0)*20
        vrel=vf-vr[:,None,:]
        root_norm=np.linalg.norm(vr,axis=-1)[:,None]
        rel_norm=np.linalg.norm(vrel,axis=-1)
        foot_norm=np.linalg.norm(vf,axis=-1)
        # Geometric near-floor mask only; no learned B6 labels are used here.
        h=joints[:-1,[7,8],1]
        active=(h>=-0.06)&(h<=0.06)
        denom=root_norm+rel_norm
        canc=1-foot_norm/np.maximum(denom,1e-8)
        weights=active.astype(np.float64)
        cancel=float((canc*weights).sum()/weights.sum()) if weights.sum() else None
        net=float(np.linalg.norm(root[-1]-root[0]))
        # Pose amplitude removes global root translation to avoid mistaking travel for articulation.
        relative=joints-joints[:,0:1]
        amp=float(np.sqrt(np.mean((relative-relative.mean(axis=0,keepdims=True))**2)))
        out.append({'root_net_displacement_m':net,'motion_amplitude_m':amp,
                    'root_foot_cancellation':cancel,
                    'geometry_near_ground_speed_mps':float(foot_norm[active].mean()) if active.any() else None,
                    'near_ground_penetration_fraction':float(np.mean(h[active]<-.005)) if active.any() else None})
    return out

