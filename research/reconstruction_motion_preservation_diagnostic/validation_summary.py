"""Summarize derivative checks and matched native rollout NLL."""
import json
import numpy as np
from .common import OUT,VARIANTS
from .summarize import load,stat

def main():
    result={}
    f=[load(p) for p in (OUT/'finite_check_results').glob('*.json')]
    result['physical_fd']={}
    for h in ('0.0001','1e-05','1e-06'):
        x=[abs(q['analytic']-q['finite_difference'][h])/(1+abs(q['analytic']))
            for r in f for d in r['checks'].values() for q in d.values()]
        result['physical_fd'][h]=np.quantile(x,[.5,.95,1]).tolist()
    f=[load(p) for p in (OUT/'native_direction_results').glob('*.json')]
    result['native_fd']={}
    for h in ('1e-05','0.0001','0.001','0.01'):
        x=[abs(q['analytic']-q['finite_difference_by_h'][h]) for r in f for q in r['directions'].values()]
        result['native_fd'][h]=np.quantile(x,[.5,.95,1]).tolist()
    support=[load(p) for p in (OUT/'support_trace_results').glob('*.json')]
    result['support_trace']={}
    for v in VARIANTS:
        rr=[r for r in support if r['variant']==v and r['t']==25]
        result['support_trace'][v]={k:{d:stat([r['terms'][k][d] for r in rr])
            for d in ('root_reduction_derivative','relative_reduction_derivative')}
            for k in ('stick','slide','free')}
    rollout={}
    for v in VARIANTS:
        rr=[r for p in (OUT/'rollout_results').glob(v+'_*.json') for r in load(p)]
        rollout[v]={k:stat([r[k] for r in rr]) for k in ('height','pitch','velocity','parity_root_abs')}
    result['native_rollout']=rollout
    (OUT/'results/validation_summary.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
