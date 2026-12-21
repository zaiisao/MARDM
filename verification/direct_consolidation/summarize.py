"""Summarize reproduced D and compare against the immutable archived metrics."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).parent
archive=HERE/'archived_native_02000.json'
data=json.loads((HERE/'checkpoint_parity.json').read_text())
cases=data['cases']
def summarize(rows):
    keys=set().union(*(r.keys() for r in rows))
    out={}
    for k in sorted(keys):
        vals=[r[k] for r in rows if isinstance(r.get(k),(int,float))]
        if vals:out[k]=dict(mean=float(np.mean(vals)),n=len(vals))
    return out
out=dict(sources=len(cases),parity_count=sum(c['parity'] for c in cases),
         max_abs_m=max(c['max_abs_m'] for c in cases),max_rms_m=max(c['rms_m'] for c in cases),
         metrics=summarize([c['metrics'] for c in cases]),
         responses=summarize([c['responses'] for c in cases]))
if archive.exists():
    old=json.loads(archive.read_text())
    correct={r['source']:r for r in old if r['mode']=='correct'}
    maxdiff={}
    for c in cases:
        r=correct[c['source']]
        for k,v in c['metrics'].items():
            if isinstance(v,(int,float)) and isinstance(r.get(k),(int,float)):
                maxdiff[k]=max(maxdiff.get(k,0.),abs(v-r[k]))
    out['archived_correct_max_metric_difference']=maxdiff
    out['archived_responses']={}
    for mode in ('shifted','side_swapped','slide_swapped'):
        rows=[r for r in old if r['mode']=='response_'+mode]
        out['archived_responses'][mode]=summarize([{'value':r['directional']} for r in rows])
(HERE/'reproduction_summary.json').write_text(json.dumps(out,indent=2)+'\n')
