"""Summarize fixed-panel reconstruction advantage with source bootstrap."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
p=Path(__file__).parent
out={}
for f in sorted(p.glob('teacher_*.json')):
    if f.name=='teacher_summary.json':continue
    rows=json.loads(f.read_text())
    groups=defaultdict(list)
    for r in rows:
        for key in ('all',f"t={r['t']}",f"mask={r['ratio']}",f"t={r['t']},mask={r['ratio']}",f"category={r.get('category','unlabelled')}"):
            groups[key].append(r)
    result={}
    for key,rs in groups.items():
        by=defaultdict(list)
        for r in rs:by[r['source']].append(r)
        vals={}
        for field in ('correct','shifted','shuffled','absent'):
            x=np.array([np.mean([r[field] if field=='correct' else r[field]-r['correct'] for r in a]) for a in by.values()])
            rng=np.random.default_rng(1234)
            b=x[rng.integers(len(x),size=(2000,len(x)))].mean(1)
            vals[field]=dict(mean=float(x.mean()),ci95=np.quantile(b,[.025,.975]).tolist(),n_sources=len(x))
        result[key]=vals
    out[f.stem]=result
(p/'TEACHER_SUMMARY.json').write_text(json.dumps(out,indent=2)+'\n')
