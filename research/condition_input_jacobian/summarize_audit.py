#!/usr/bin/env python3
"""Summarize the frozen directional sensitivity audit without mixing physical units."""
import argparse, csv, json, statistics
from collections import defaultdict
from pathlib import Path

def median(xs):
    xs=list(xs)
    return statistics.median(xs) if xs else None

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results',default='research/condition_input_jacobian/results')
    a=p.parse_args();out=Path(a.results)
    rows=[json.loads(line) for line in (out/'cases.jsonl').read_text().splitlines()]
    groups=defaultdict(list)
    for r in rows:
        if r['status']=='ok':groups[(r['model'],r['context'],r['kind'],r['metric'])].append(r)
    fields=['model','context','edit','metric','n','fd_valid','resolved_positive','resolved_negative',
            'endpoint_positive','endpoint_median','derivative_median','target_abs_median','outside_abs_median',
            'E_relative','K_relative','H_relative','pred_relative']
    with (out/'sensitivity_by_edit.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader()
        for (m,c,k,t),rs in sorted(groups.items()):
            v=[r for r in rs if r['derivative_valid']]
            row=dict(model=m,context=c,edit=k,metric=t,n=len(rs),fd_valid=len(v),
                 resolved_positive=sum(r['derivative']>r['fd_tolerance'] for r in v),
                 resolved_negative=sum(r['derivative'] < -r['fd_tolerance'] for r in v),
                 endpoint_positive=sum(r['endpoint_effect']>0 for r in rs),
                 endpoint_median=median(r['endpoint_effect'] for r in rs),
                 derivative_median=median(r['derivative'] for r in v),
                 target_abs_median=median(r['endpoint_target_abs'] for r in rs if r['endpoint_target_abs'] is not None),
                 outside_abs_median=median(r['endpoint_outside_abs'] for r in rs if r['endpoint_outside_abs'] is not None))
            row.update({s+'_relative':median(r['stage'][s]['relative_tangent_rms'] for r in rs) for s in ('E','K','H','pred')})
            w.writerow(row)
    # Pair the identical source, context and edit. Stage ratios are relative to
    # each stage's own baseline, not comparable physical units.
    idx={(r['model'],r['index'],r['context'],r['kind']):r for r in rows if r['status']=='ok'}
    paired=[]
    for model in ('ema_10000','J3_reference'):
        contexts=sorted({r['context'] for r in rows if r.get('model')==model})
        for ctx in contexts:
            pairs=[(idx['ema_0',i,ctx,k],r) for (m,i,c,k),r in idx.items()
                   if m==model and c==ctx and ('ema_0',i,ctx,k) in idx]
            for metric in ('height','speed','pitch'):
                v=[(x,y) for x,y in pairs if x['metric']==metric and x['derivative_valid'] and y['derivative_valid']]
                if not v:continue
                paired.append(dict(model=model,context=ctx,metric=metric,n=len(v),
                    stage_median_change={s:median(y['stage'][s]['relative_tangent_rms']-x['stage'][s]['relative_tangent_rms'] for x,y in v) for s in ('E','K','H','pred')},
                    endpoint_median_change=median(y['endpoint_effect']-x['endpoint_effect'] for x,y in v),
                    derivative_median_change=median(y['derivative']-x['derivative'] for x,y in v)))
    (out/'matched_stage_changes.json').write_text(json.dumps(paired,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
