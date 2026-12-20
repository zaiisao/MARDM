"""Paired source bootstrap for matched native-generation results."""
import json,gzip,glob
from pathlib import Path
import numpy as np
OUT=Path(__file__).parent
def res_keys(rows):
    return set(next(iter(rows.values())))-{'index','source','mode'}
def main():
    raw={p.name.removeprefix('metrics_').removesuffix('.json.gz'):json.load(gzip.open(p,'rt'))
         for p in OUT.glob('metrics_*.json.gz')}
    summary={}
    for tag,rows in raw.items():
        modes={}
        for r in rows:modes.setdefault(r['mode'],{})[r['source']]=r
        res={}
        for mode,by in modes.items():
            vals={}
            for k in next(iter(by.values())):
                if k in ('index','source','mode'):continue
                v=[r[k] for r in by.values() if r[k] is not None]
                if v:vals[k]=dict(mean=float(np.mean(v)),n=len(v))
            res[mode]=vals
        paired={}
        if 'correct' in modes:
            for mode,by in modes.items():
                if mode=='correct':continue
                delta={}
                for k in res['correct']:
                    v=[modes['correct'][i][k]-by[i][k] for i in sorted(modes['correct'].keys()&by.keys())
                       if modes['correct'][i][k] is not None and by[i][k] is not None]
                    if not v:continue
                    x=np.asarray(v);rng=np.random.default_rng(1234)
                    b=x[rng.integers(len(x),size=(2000,len(x)))].mean(1)
                    delta[k]=dict(mean=float(x.mean()),ci95=np.quantile(b,[.025,.975]).tolist(),n=len(x))
                paired['correct_minus_'+mode]=delta
        summary[tag]=dict(modes=res,paired=paired)
    cross={}
    base={r['source']:r for r in raw.get('00000_cfg1_n18',[]) if r['mode']=='correct'}
    for tag,rows in raw.items():
        if tag in ('00000_cfg1_n18',):continue
        cur={r['source']:r for r in rows if r['mode']=='correct'}
        if not base or not cur:continue
        delta={}
        for k in res_keys(base):
            v=[cur[i][k]-base[i][k] for i in base.keys()&cur.keys()
               if cur[i][k] is not None and base[i][k] is not None]
            if not v:continue
            x=np.asarray(v);rng=np.random.default_rng(1234)
            b=x[rng.integers(len(x),size=(2000,len(x)))].mean(1)
            delta[k]=dict(mean=float(x.mean()),ci95=np.quantile(b,[.025,.975]).tolist(),n=len(x))
        cross[tag+'_minus_P0_cfg1']=delta
    summary['_cross_checkpoint']=cross
    (OUT/'GENERATION_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
