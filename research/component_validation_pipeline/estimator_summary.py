"""Clustered summaries for native/proxy estimators and adaptive signal localization."""
from common import *
from cv_stats import ci
from collections import defaultdict

def main():
 out={}
 rows=json.loads((STORE/'training_estimator.json').read_text())
 for model in ('P0','J3'):
  for mode in ('correct','shifted'):
   for lo,hi in ((0,49),(0,9),(10,24),(25,39),(40,49)):
    rs=[r for r in rows if r['model']==model and r['condition']==mode and r.get('lo')==lo and r.get('hi')==hi]
    by=defaultdict(list)
    for r in rs:by[r['source']].append(r)
    if by:out[f'{model}_{mode}_native_{lo}_{hi}']={k:ci([np.mean([r[k] for r in rr if r[k] is not None]) for rr in by.values() if any(r[k] is not None for r in rr)])
      for k in ('native_mse','vlb_sum_per_token','endpoint_nll','reverse_kl')}
   rs=[r for r in rows if r['model']==model and r['condition']==mode and 'height_nll' in r]
   by=defaultdict(list)
   for r in rs:by[r['source']].append(r)
   out[f'{model}_{mode}_physical']={k:ci([np.mean([r[k] for r in rr]) for rr in by.values()])
      for k in ('height_nll','pitch_nll','velocity_nll')}
 sig=json.loads((STORE/'signal.json').read_text());summary={}
 for model in ('P0','J3'):
  for t in (25,49):
   for mode in ('within_token_reverse','left_shift','shifted'):
    rs=[r for r in sig if r['model']==model and r['t']==t and r['condition']==mode]
    if not rs:continue
    item={k:ci([r[k] for r in rs]) for k in rs[0] if k not in ('source','model','t','condition','layer_rms')}
    item['layer_rms']=[ci([r['layer_rms'][i] for r in rs]) for i in range(len(rs[0]['layer_rms']))]
    summary[f'{model}_t{t}_{mode}']=item
 dump(HERE/'results'/'training_estimator_summary.json',out)
 dump(HERE/'results'/'conditioning_trace_summary.json',summary)
if __name__=='__main__':
 main()
 dump(STORE/'estimator_summary_complete.json',dict(status='complete'))
