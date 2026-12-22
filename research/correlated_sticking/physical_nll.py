"""Evaluate frozen physical factors on saved generated-motion residuals."""
import argparse,gzip,json,math
from pathlib import Path
import numpy as np
import torch
from models.correlated_sticking import sticking_nll
from models.foot_contact.semantics import classify_contact_transitions,STICK
from research.canonical_physics_continuation.evaluate import PANEL,ARCHIVE

def compute(directory,sc,sigma):
    rows=json.loads(PANEL.read_text())['rows'];out=[]
    with np.load(directory/'residuals.npz') as f:
        def arr(key):
            return np.asarray(f[key],dtype=np.float64) if key in f else np.empty(0,dtype=np.float64)
        for start in range(0,len(rows),4):
            with np.load(ARCHIVE/f'step_02000_{start:03d}.npz') as a:
                lens=a['lengths'];states=a['states']
            for j,L in enumerate(lens):
                i=start+j;prefix=f'{i:03d}_'
                h=arr(prefix+'contact_height');p=arr(prefix+'flat_pitch')
                low=arr(prefix+'penetration')
                st=torch.as_tensor(states[j,:,:L])
                mask=(classify_contact_transitions(st[:,:-1],st[:,1:])==STICK)
                v=torch.zeros(1,2,int(L)-1,2,dtype=torch.double)
                vv=arr(prefix+'stick_velocity').reshape(-1,2)
                v[0][mask]=torch.from_numpy(vv)
                height=.5*float(np.square(h/sc['contact_height_sd']).sum())
                pitch=.5*float(np.square(p/sc['flat_pitch_sd']).sum())
                penetration=.5*float(np.square(np.maximum(-low,0)/sc['contact_height_sd']).sum())
                independent=float(sticking_nll(v,mask[None],sc['stick_speed_sd'],0.))
                correlated=float(sticking_nll(v,mask[None],sc['stick_speed_sd'],sigma))
                out.append(dict(source=rows[i]['source'],height=height,pitch=pitch,penetration=penetration,
                  sticking_independent=independent,sticking_correlated=correlated,
                  total_independent=height+pitch+penetration+independent,
                  total_correlated=height+pitch+penetration+correlated,stick_edges=int(mask.sum())))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2)
    with gzip.open(a.run/'00000_raw.json.gz','rt') as f:sc=json.load(f)['scales']
    sigma=json.loads(Path(__file__).with_name('calibration.json').read_text())['sigma_position_m']
    dirs={p.name.removesuffix('_vis'):p for p in a.run.glob('*_vis')}
    for name,server in [('joint','derived_nll_25_20261222'),('reconstruction','derived_reconstruction_control_20261222')]:
        for kind in ('raw','ema'):dirs[name+'_'+kind]=Path('/disk1/jaehoon')/server/f'00025_{kind}_vis'
    result={};means={}
    for tag,directory in sorted(dirs.items()):
        rows=compute(directory,sc,sigma);result[tag]=rows
        means[tag]={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='source'}
    with gzip.open(a.out/'physical_nll_sources.json.gz','wt') as f:json.dump(result,f,separators=(',',':'))
    (a.out/'physical_nll_means.json').write_text(json.dumps(means,indent=2)+'\n')
if __name__=='__main__':main()
