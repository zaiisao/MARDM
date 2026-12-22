"""Verify source/frame alignment against the archived reference motions."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from research.canonical_physics_continuation.evaluate import PANEL,ARCHIVE
from research.upstream_aligned_continuation.run import CACHE,DATA
from utils.motion_process import recover_from_ric

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2)
    val=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    rows=json.loads(PANEL.read_text())['rows'];checks=[]
    for start in range(0,len(rows),4):
        with np.load(ARCHIVE/f'step_02000_{start:03d}.npz') as ar:
            for j,r in enumerate(rows[start:start+4]):
                i,_,lo,hi=r['entry'];L=int(ar['lengths'][j])
                assert L==min(hi-lo,196)//4*4
                mid=val['motions'][i]['mid']
                raw=np.load(DATA/'new_joint_vecs'/f'{mid}.npy')[lo:lo+L,:67].astype('float32')
                world=recover_from_ric(torch.from_numpy(raw),22).numpy()
                err=float(np.max(np.abs(world-ar['reference'][j,:L])))
                assert err<2e-5,(r['source'],err)
                checks.append(dict(source=r['source'],motion_id=mid,start=lo,frames=L,max_abs_m=err))
    a.out.write_text(json.dumps(dict(passed=True,checks=checks,
        max_abs_m=max(r['max_abs_m'] for r in checks)),indent=2)+'\n')
if __name__=='__main__':main()
