"""Descriptive episode types; these thresholds are evaluation-only proxies."""
import argparse,gzip,json
from pathlib import Path
import numpy as np

def classify(e):
    peak=e['peak_cm']
    if peak<1e-9:return 'stationary'
    if e['jitter_rms_cm']>=e['lowpass_peak_cm']:return 'jitter_dominated'
    if e['net_cm']<=.2*peak:return 'outward_return'
    if e['net_cm']>=.8*peak and e['excursion_duration_s']>=.1:return 'sustained'
    return 'mixed'

def main():
    p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    out={}
    for path in sorted(a.dir.glob('*_episodes.json.gz')):
        with gzip.open(path,'rt') as f:rows=json.load(f)
        cats={}
        for row in rows:
            for e in row['episodes']:
                cats.setdefault(classify(e),[]).append(e)
        out[path.name.removesuffix('_episodes.json.gz')]={k:dict(count=len(v),
          mean_peak_cm=float(np.mean([e['peak_cm'] for e in v])),
          mean_net_cm=float(np.mean([e['net_cm'] for e in v])),
          mean_duration_s=float(np.mean([e['duration_s'] for e in v])),
          mean_excursion_duration_s=float(np.mean([e['excursion_duration_s'] for e in v])),
          mean_jitter_cm=float(np.mean([e['jitter_rms_cm'] for e in v]))) for k,v in cats.items()}
    (a.dir/'episode_types.json').write_text(json.dumps(dict(
      definition='Exploratory proxies only. Jitter dominated when jitter RMS >= low-pass peak; otherwise return if net <= 20% of peak, sustained if net >= 80% of peak and half-peak span >= 0.1 s, mixed otherwise. Five-frame boxcar as in prior evaluation. Short episodes are difficult to classify. Counts are descriptive, not independent samples.',
      results=out),indent=2)+'\n')
if __name__=='__main__':main()
