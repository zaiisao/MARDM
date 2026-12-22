"""Audit both feet on saved paired world motions, without running the generator."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,classify_contact_transitions,STICK,SLIDE
from .summarize import write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);rows=[]
    for path in sorted((a.run/'motions').glob('*.npz')):
        with np.load(path) as f:
            st=torch.as_tensor(f['states']).long();g=torch.as_tensor(f['geometry'])
            ws=[torch.as_tensor(f[k]) for k in ('before_world','after_world')]
        cls=classify_contact_transitions(st[:,:-1],st[:,1:])
        ix=support_indices(st[:,1:])[...,None,None].expand(-1,-1,1,3)
        speeds=[]
        for w in ws:
            pts=support_point_positions(w[:,[7,8]].transpose(0,1),w[:,[10,11]].transpose(0,1),g)
            u=(pts[:,1:].gather(2,ix)-pts[:,:-1].gather(2,ix)).squeeze(2)[...,[0,2]]*20
            speeds.append(u.norm(dim=-1))
        row={'case':path.stem}
        for name,kind in [('stick',STICK),('slide',SLIDE)]:
            for side in range(2):
                m=cls[side]==kind
                row[f'{name}_{side}']=[float(v[side][m].mean()*100) for v in speeds] if m.any() else None
        rows.append(row)
    write_json(a.run/'collateral.json',rows)
if __name__=='__main__':main()
