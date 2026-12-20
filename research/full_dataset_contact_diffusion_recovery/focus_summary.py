"""Paired source-level contrasts for the final report."""
import gzip,json
from pathlib import Path
from collections import defaultdict
import numpy as np
p=Path(__file__).parent
def boot(values):
    x=np.asarray(values,dtype=float)
    if not len(x):return None
    rng=np.random.default_rng(1234)
    b=x[rng.integers(len(x),size=(2000,len(x)))].mean(1)
    return dict(mean=float(x.mean()),ci95=np.quantile(b,[.025,.975]).tolist(),n=len(x))
def metrics(tag,mode):
    with gzip.open(p/f'metrics_{tag}.json.gz','rt') as f:
        return {r['source']:r for r in json.load(f) if r['mode']==mode}
def contrast(a,b):
    out={}
    for k in next(iter(a.values())):
        if k in ('source','index','mode'):continue
        x=[a[i][k]-b[i][k] for i in sorted(a.keys()&b.keys()) if a[i][k] is not None and b[i][k] is not None]
        out[k]=boot(x)
    return out
out={}
a=metrics('10000_cfg1_n18','correct')
out['cfg45_minus_cfg1']=contrast(metrics('10000_cfg4.5_n18','correct'),a)
out['final_minus_P0']=contrast(a,metrics('00000_cfg1_n18','correct'))
out['final_minus_J3']=contrast(a,metrics('J3_cfg1_n18','correct'))
for mode in ('shifted','shuffled','absent','prior','side_swapped','reversed'):
    tag='10000_cfg1_n18'+('_reversed' if mode=='reversed' else '')
    out['correct_minus_'+mode]=contrast(a,metrics(tag,mode))
t0=json.loads((p/'teacher_00000.json').read_text());t1=json.loads((p/'teacher_10000.json').read_text())
def teacher(rows):
    d=defaultdict(list)
    for r in rows:d[r['source']].append(r)
    return d
d0,d1=teacher(t0),teacher(t1)
out['teacher_final_minus_initial']={}
for k in ('correct','shifted','shuffled','absent'):
    def val(rs):
        return np.mean([r[k] if k=='correct' else r[k]-r['correct'] for r in rs])
    out['teacher_final_minus_initial'][k]=boot([val(d1[i])-val(d0[i]) for i in sorted(d0.keys()&d1.keys())])
resp=json.loads((p/'responses_10000_cfg1_n18.json').read_text())
out['response_projection']={k:boot([r['projection'] for r in rows if r['projection'] is not None]) for k,rows in resp.items()}
with gzip.open(p/'event_details.json.gz','rt') as f:ev=json.load(f)
out['event_counts']={}
for tag,rows in ev.items():
    out['event_counts'][tag]={}
    for name in ('onset','release'):
        ref=sum(r[name]['reference'] for r in rows.values())
        pred=sum(r[name]['predicted'] for r in rows.values())
        tp=sum(r[name]['matched'] for r in rows.values())
        out['event_counts'][tag][name]=dict(reference=ref,predicted=pred,matched=tp,
            precision=tp/pred if pred else None,recall=tp/ref if ref else None)
(p/'RESULTS_FOCUS.json').write_text(json.dumps(out,indent=2)+'\n')
