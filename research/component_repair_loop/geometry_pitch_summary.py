"""Recover per-source pitch RMSE from the Gaussian factor scores saved in generation."""
from common import *
import argparse

def main(split,n,which):
 tag='' if which=='P0' else '_'+which
 folder=STORE/f'geometry_anatomical_generation_{split}_{n}{tag}'
 rows=[r for p in sorted(folder.glob('*.json')) for r in read(p)]
 assert len(rows)==n
 sc=read(baseline.STORE/'scales_64.json')
 out={}
 for arm in rows[0]['arms']:
  out[arm]={}
  for level in ('own','anatomical'):
   out[arm][level]={}
   for key,sd in [('flat_pitch',sc['flat_pitch_sd']),('other_pitch',sc['other_pitch_sd'])]:
    vals=[r['arms'][arm][level]['residual_nll'][key] for r in rows]
    # Mean Gaussian NLL = log(sd sqrt(2 pi)) + MSE / (2 sd^2).
    rmse=[sd*np.sqrt(max(0.,2*(v-np.log(sd*np.sqrt(2*np.pi))))) for v in vals if v is not None]
    out[arm][level][key+'_rmse_rad']=ci(rmse)
 dump(HERE/f'results/geometry_pitch_{split}_{n}{tag}.json',
  dict(n=n,model=which,levels=out,scope='Per-source RMSE from the mean Gaussian pitch factor NLL, using the same target and SD. Flat target depends on evaluated geometry. Derived speed-magnitude scores in generation are Gaussian moment proxies, not production likelihood factors.'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--split',default='development');p.add_argument('--n',type=int,default=24);p.add_argument('--model',default='P0');a=p.parse_args();main(a.split,a.n,a.model)
