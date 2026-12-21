"""Pair final Jacobian audit with the prior reconstruction checkpoint audit."""
import json
from collections import defaultdict
from statistics import median
from research.physical_likelihood_continuation.common import OUT,ROOT

def read(p):return [json.loads(l) for l in p.read_text().splitlines()]
old=read(ROOT/'research/condition_input_jacobian/results/cases.jsonl')
new=read(OUT/'jacobian/cases.jsonl')
idx={(r['index'],r['context'],r['kind']):r for r in old if r.get('model')=='ema_10000' and r['status']=='ok'}
groups=defaultdict(list)
for r in new:
    key=(r['index'],r.get('context'),r.get('kind'))
    if r['status']=='ok' and key in idx and r['derivative_valid'] and idx[key]['derivative_valid']:
        groups[(r['context'],r['kind'],r['metric'])].append((idx[key],r))
out=[]
for (context,kind,metric),pairs in sorted(groups.items()):
    out.append(dict(context=context,edit=kind,metric=metric,n=len(pairs),
        baseline_endpoint_median=median(a['endpoint_effect'] for a,b in pairs),
        final_endpoint_median=median(b['endpoint_effect'] for a,b in pairs),
        paired_endpoint_change_median=median(b['endpoint_effect']-a['endpoint_effect'] for a,b in pairs),
        paired_derivative_change_median=median(b['derivative']-a['derivative'] for a,b in pairs),
        final_positive=sum(b['endpoint_effect']>0 for a,b in pairs)))
(OUT/'JACOBIAN_COMPARISON.json').write_text(json.dumps(out,indent=2)+'\n')
