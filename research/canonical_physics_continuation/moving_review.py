"""Paired moving-source movement review; caption rule fixed to runner's rule."""
import argparse,gzip,json,re
from pathlib import Path
import numpy as np
from .evaluate import PANEL

def review(directory,step,kind):
    moving={r['source'] for r in json.loads(PANEL.read_text())['rows']
            if re.search(r'walk|run|jog|jump|hop|slide|shuffle|dance|stroll|turn',r['caption'],re.I)}
    def read(s):
        with gzip.open(directory/f'step_{s:05d}_{kind}.json.gz','rt') as f:
            return {r['source']:r for r in json.load(f)['rows'] if r['mode']=='correct'}
    b,c=read(0),read(step);out={}
    for k in ('root_speed_m_s','swing_speed_m_s'):
        ids=sorted(s for s in moving if s in b and s in c and b[s].get(k) is not None and c[s].get(k) is not None)
        if not ids:continue
        x=np.array([b[s][k] for s in ids]);y=np.array([c[s][k] for s in ids])
        rng=np.random.default_rng(1);i=rng.integers(0,len(x),(10000,len(x)))
        ratios=y[i].mean(1)/x[i].mean(1)-1
        out[k]=dict(n=len(ids),baseline=float(x.mean()),current=float(y.mean()),
          relative_change=float(y.mean()/x.mean()-1),ci95=np.quantile(ratios,[.025,.975]).tolist())
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('step',type=int)
    a=p.parse_args()
    for kind in ('raw','ema'):
        out=a.directory/f'moving_{a.step:05d}_{kind}.json'
        out.write_text(json.dumps(review(a.directory,a.step,kind),indent=2)+'\n')
