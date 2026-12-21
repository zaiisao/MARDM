"""Paired source bootstrap versus initialization for each native generation milestone."""
import argparse,gzip,json
from pathlib import Path
import numpy as np

def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)['rows']

def compare(base,rows):
    b={r['source']:r for r in base if r['mode']=='correct'}
    c={r['source']:r for r in rows if r['mode']=='correct'}
    out={}
    for k in ('stick_cm_s','stick_episode_drift_cm','contact_event_f1_100ms','event_error_s',
              'root_travel_m','root_speed_m_s','swing_speed_m_s','penetration_cm','text_cosine'):
        dif=[c[s][k]-b[s][k] for s in b if s in c and b[s].get(k) is not None and c[s].get(k) is not None]
        if not dif:continue
        x=np.asarray(dif);rng=np.random.default_rng(91019)
        means=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
        out[k]=dict(n=len(x),paired_mean_difference=float(x.mean()),ci95=np.quantile(means,[.025,.975]).tolist())
    response={}
    for k in ('shifted','side_swapped','slide_swapped'):
        vals=[r[k] for r in rows if r['mode']=='response' and r.get(k) is not None]
        if vals:response[k]=dict(n=len(vals),mean=float(np.mean(vals)))
    return dict(correct_vs_initial=out,plan_response=response)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);a=p.parse_args()
    for kind in ('raw','ema'):
        base=read(a.results/f'step_00000_{kind}.json.gz')
        for f in sorted(a.results.glob(f'step_*_{kind}.json.gz')):
            f.with_suffix('').with_suffix('.summary.json').write_text(json.dumps(compare(base,read(f)),indent=2)+'\n')
