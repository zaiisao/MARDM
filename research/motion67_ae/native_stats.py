"""Fit native statistics on train only, using utils/cal_mean_std.py grouping."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
 d=Path('/disk1/jaehoon/motion-diffusion-model-dataset/HumanML3D')
 out=Path(a.out);out.mkdir(exist_ok=False,parents=True)
 s=np.zeros(67);q=np.zeros(67);n=0;used=[]
 for mid in (d/'train.txt').read_text().splitlines():
  f=d/'new_joint_vecs'/f'{mid}.npy'
  if not f.exists():continue
  x=np.load(f)[:,:67].astype(np.float64)
  if not np.isfinite(x).all():continue
  s+=x.sum(0);q+=(x*x).sum(0);n+=len(x);used.append(mid)
 mu=s/n;sd=np.sqrt(np.maximum(q/n-mu*mu,1e-14))
 for l,r in [(0,1),(1,3),(3,4),(4,67)]:sd[l:r]=sd[l:r].mean()
 np.savez(out/'native_train_stats.npz',mean=mu.astype('float32'),std=sd.astype('float32'))
 (out/'manifest.json').write_text(json.dumps(dict(split='train.txt',frames=n,motions=len(used),ids_sha256=hashlib.sha256(('\n'.join(used)).encode()).hexdigest(),grouping='utils/cal_mean_std.py: [0:1], [1:3], [3:4], [4:67]'),indent=2))
if __name__=='__main__':main()
