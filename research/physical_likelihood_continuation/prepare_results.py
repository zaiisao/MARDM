"""Copy compact historical references and summarize source-paired evaluations."""
import gzip,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from research.physical_likelihood_continuation.common import OUT,ROOT
OLD=ROOT/'research/full_dataset_contact_diffusion_recovery'
def read(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def boot(x):
    x=np.asarray(x,dtype=float)
    if not len(x):return None
    rng=np.random.default_rng(1234)
    return dict(mean=float(x.mean()),ci95=np.quantile(x[rng.integers(len(x),size=(2000,len(x)))].mean(1),[.025,.975]).tolist(),n=len(x))
def by(rows,mode):
    return {r['source']:r for r in rows if r['mode']==mode}
def contrast(a,b):
    out={}
    if not a or not b:return out
    for k in next(iter(a.values())):
        if k in ('source','index','mode'):continue
        vals=[a[i][k]-b[i][k] for i in sorted(a.keys()&b.keys()) if a[i][k] is not None and b[i][k] is not None]
        out[k]=boot(vals)
    return out
def main():
    refs={name:read(OLD/f'metrics_{tag}.json.gz') for name,tag in
        [('reconstruction','10000_cfg1_n18'),('P0','00000_cfg1_n18'),('J3','J3_cfg1_n18')]}
    summary={'references':{},'evaluations':{},'paired':{}}
    for name,rows in refs.items():
        for mode in ('correct','recorded','ae'):
            a=by(rows,mode)
            summary['references'][name+'_'+mode]={k:boot([r[k] for r in a.values() if r[k] is not None])
                 for k in next(iter(a.values())) if k not in ('source','index','mode')}
    for path in sorted(OUT.glob('metrics_*.json.gz')):
        tag=path.name[len('metrics_'):-len('.json.gz')];rows=read(path)
        modes=sorted({r['mode'] for r in rows})
        summary['evaluations'][tag]={}
        for mode in modes:
            a=by(rows,mode)
            summary['evaluations'][tag][mode]={k:boot([r[k] for r in a.values() if r[k] is not None])
                for k in next(iter(a.values())) if k not in ('source','index','mode')}
        if 'correct' in modes:
            a=by(rows,'correct')
            for name,ref in refs.items():summary['paired'][tag+'_minus_'+name]=contrast(a,by(ref,'correct'))
            for mode in modes:
                if mode not in ('correct','recorded','ae'):
                    summary['paired'][tag+'_correct_minus_'+mode]=contrast(a,by(rows,mode))
    p1=OUT/'metrics_00500_cfg1_n18.json.gz';p2=OUT/'metrics_00500_cfg4.5_n18.json.gz'
    if p1.exists() and p2.exists():
        summary['paired']['final_cfg45_minus_cfg1']=contrast(by(read(p2),'correct'),by(read(p1),'correct'))
    raw0=OUT/'metrics_00000_cfg1_n18_rawbaseline.json.gz'
    raw1=OUT/'metrics_00500_cfg1_n18_raw.json.gz'
    if raw0.exists() and raw1.exists():
        summary['paired']['final_raw_minus_initial_raw']=contrast(by(read(raw1),'correct'),by(read(raw0),'correct'))
    (OUT/'RESULTS.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
