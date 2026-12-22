"""Recover relative support trajectories from archived signed sticking velocities.

Each sticking run retains a single state/support point. Integration gives
horizontal displacement relative to its first frame, including returning glides.
"""
import argparse,json,gzip
from pathlib import Path
import numpy as np
import torch
from models.foot_contact.semantics import classify_contact_transitions,STICK
from research.canonical_physics_continuation.evaluate import PANEL,ARCHIVE

def extract(residual_path):
    rows=json.loads(PANEL.read_text())['rows'];out=[]
    with np.load(residual_path) as res:
        for start in range(0,len(rows),4):
            with np.load(ARCHIVE/f'step_02000_{start:03d}.npz') as f:
                lens=f['lengths'];states=f['states']
            for j,L in enumerate(lens):
                i=start+j;st=torch.as_tensor(states[j,:,:L])
                stick=(classify_contact_transitions(st[:,:-1],st[:,1:])==STICK).numpy()
                key=f'{i:03d}_stick_velocity'
                vel=res[key] if key in res else np.empty((0,2))
                assert len(vel)==stick.sum()
                allv=np.zeros((*stick.shape,2),dtype=np.float64);allv[stick]=vel
                episodes=[]
                for foot in range(2):
                    changes=np.diff(np.pad(stick[foot].astype(np.int8),(1,1)))
                    for lo,hi in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
                        x=np.concatenate([np.zeros((1,2)),np.cumsum(allv[foot,lo:hi]*.05,axis=0)])*100
                        smooth=np.stack([np.convolve(np.pad(x[:,k],(2,2),mode='edge'),np.ones(5)/5,'valid') for k in range(2)],-1)
                        dist=np.linalg.norm(x-x[0],axis=-1)
                        low=np.linalg.norm(smooth-smooth[0],axis=-1)
                        peak=float(dist.max());peaklow=float(low.max())
                        above=np.flatnonzero(low>=peaklow*.5) if peaklow>1e-12 else []
                        episodes.append(dict(foot=foot,start_frame=int(lo),duration_s=float((hi-lo)*.05),
                          peak_cm=peak,lowpass_peak_cm=peaklow,endpoint_cm=float(dist[-1]),
                          jitter_rms_cm=float(np.sqrt(np.mean(np.sum((x-smooth)**2,axis=-1)))),
                          time_to_peak_s=float(np.argmax(dist)*.05),
                          half_peak_span_s=float((above[-1]-above[0])*.05) if len(above) else 0.))
                out.append(dict(source=rows[i]['source'],episodes=episodes))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--residual',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with gzip.open(a.out,'wt') as f:json.dump(extract(a.residual),f,allow_nan=False)
if __name__=='__main__':main()
