"""Aggregate matched source grids and gradients, with source bootstrap intervals."""
import json
from pathlib import Path
import numpy as np
from research.reconstruction_motion_preservation_diagnostic.common import VARIANTS
from research.reconstruction_motion_preservation_diagnostic.landscape import GRID
OUT=Path(__file__).resolve().parent
KEYS=('reconstruction','height','pitch','velocity','penetration','physical','combined',
      'historical_reconstruction','historical_physical','historical_combined','root_speed',
      'swing_speed','body_speed','sticking_cm_s','drift_cm','decoded_mse_to_recorded')

def stats(x):
    x=np.asarray([v for v in x if v is not None],float)
    if not len(x):return dict(n=0,mean=None,ci95=None)
    rng=np.random.default_rng(3407)
    bs=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
    return dict(n=len(x),mean=float(x.mean()),ci95=np.quantile(bs,[.025,.975]).tolist())

def main():
    result={'landscapes':{},'directions':{}}
    for v in ('recorded',)+VARIANTS:
        files=sorted((OUT/'results/landscapes').glob(v+'_*.json'))
        assert len(files)==48,(v,len(files))
        rows=[json.loads(f.read_text()) for f in files]
        cells={}
        for j,(a,b) in enumerate((a,b) for a in GRID for b in GRID):
            rr=[r[j] for r in rows]
            cells[f'{a},{b}']={k:stats([r[k] for r in rr]) for k in KEYS}
            cells[f'{a},{b}']['invalid_count']=sum(r['unreachable']>0 or r['bone_max_error']>.005 for r in rr)
        paired={}
        for a in (0.,.25,.5,.75):
            j=list((x,y) for x in GRID for y in GRID).index((a,1.))
            ref=list((x,y) for x in GRID for y in GRID).index((1.,1.))
            paired[str(a)]={k:stats([r[j][k]-r[ref][k] for r in rows
                 if r[j][k] is not None and r[ref][k] is not None]) for k in KEYS}
        result['landscapes'][v]=dict(cells=cells,root_only_paired=paired)
    for v in VARIANTS:
        rr=[json.loads(p.read_text()) for p in (OUT/'results/directions').glob(v+'_*.json')]
        assert len(rr)==24,(v,len(rr))
        dd={}
        for t in (5,25,45):
            for mask in (.5,1.):
                r=[x for x in rr if x['t']==t and x['mask_fraction']==mask]
                dd[f'{t}/{mask}']={k:{m:stats([x['terms'][k]['negative_gradient_movement'][m] for x in r])
                    for m in ('root_speed2','relative_foot_speed2','body_speed2')}
                    for k in ('reconstruction','height','pitch','velocity','penetration','physical')}
        result['directions'][v]=dd
    (OUT/'results/summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
