"""Offline source-paired summaries from saved generation results and residuals."""
import argparse,gzip,json,re
from pathlib import Path
import numpy as np
from research.correlated_sticking.excursions import extract
from research.canonical_physics_continuation.evaluate import PANEL
from research.canonical_corrected_training.evaluate import read

KEYS=('root_speed_m_s','root_travel_m','swing_speed_m_s','body_speed_m_s',
      'stick_cm_s','stick_episode_drift_cm','stick_velocity_rms_cm_s',
      'stick_excursion_cm','stick_lowpass_excursion_cm','stick_jitter_rms_cm',
      'stick_episode_duration_s','stick_return_distance_cm','stick_excursion_max_cm',
      'half_peak_span_s','time_to_peak_s','contact_event_f1_100ms','event_error_s',
      'penetration_cm','text_cosine','contact_height_abs_cm','pitch_abs_error_rad')

def enrich(rows,episodes):
    ep={r['source']:r['episodes'] for r in episodes}
    out=[]
    for row in rows:
        if row['mode']!='correct':continue
        e=ep[row['source']]
        extra={k:float(np.mean([v[k] for v in e])) if e else None for k in ('half_peak_span_s','time_to_peak_s')}
        # Reconstruct from velocities to provide the same measures for all arms.
        for k,field in [('stick_excursion_cm','peak_cm'),('stick_lowpass_excursion_cm','lowpass_peak_cm'),
                        ('stick_jitter_rms_cm','jitter_rms_cm'),('stick_episode_duration_s','duration_s')]:
            extra[k]=float(np.mean([v[field] for v in e])) if e else None
        extra['stick_return_distance_cm']=float(np.mean([max(0.,v['peak_cm']-v['endpoint_cm']) for v in e])) if e else None
        extra['stick_excursion_max_cm']=max((v['peak_cm'] for v in e),default=None)
        out.append(dict(row,**extra))
    return out

def paired(base,cur,keys=KEYS,subset=None):
    a={r['source']:r for r in base if r['mode']=='correct'}
    b={r['source']:r for r in cur if r['mode']=='correct'}
    out={}
    for k in keys:
        ids=[s for s in a if s in b and (subset is None or s in subset) and a[s].get(k) is not None and b[s].get(k) is not None]
        if not ids:continue
        x=np.array([a[s][k] for s in ids]);y=np.array([b[s][k] for s in ids])
        ix=np.random.default_rng(91019).integers(len(x),size=(10000,len(x)))
        out[k]=dict(n=len(x),baseline=float(x.mean()),candidate=float(y.mean()),
                    difference=float((y-x).mean()),ci95=np.quantile((y-x)[ix].mean(1),[.025,.975]).tolist())
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    moving={r['source'] for r in json.loads(PANEL.read_text())['rows'] if re.search(r'walk|run|jog|jump|hop|slide|shuffle|dance|stroll|turn',r['caption'],re.I)}
    base=Path('research/derived_nll_verification')
    controls={}
    for name,folder,server in [('joint','results','derived_nll_25_20261222'),
      ('reconstruction','reconstruction_control_results','derived_reconstruction_control_20261222')]:
        for kind in ('raw','ema'):
            ep=extract(Path('/disk1/jaehoon')/server/f'00025_{kind}_vis/residuals.npz')
            controls[name+'_'+kind]=enrich(read(base/folder/f'00025_{kind}.json.gz'),ep)
            with gzip.open(a.out/f'{name}_{kind}_episodes.json.gz','wt') as f:json.dump(ep,f,separators=(',',':'))
    result={};runs={}
    for file in sorted(a.run.glob('*.json.gz')):
        tag=file.name.removesuffix('.json.gz')
        ep=extract(a.run/f'{tag}_vis/residuals.npz')
        cur=enrich(read(file),ep);runs[tag]=cur
        with gzip.open(a.out/f'{tag}_episodes.json.gz','wt') as f:json.dump(ep,f,separators=(',',':'))
    baseline=runs['00000_raw']
    for tag,cur in runs.items():
        comp={'initial':baseline}
        if tag.startswith('00025'):
            kind=tag.split('_')[1]
            comp.update({name:controls[name+'_'+kind] for name in ('joint','reconstruction')})
        result[tag]={name:dict(all=paired(ref,cur),moving=paired(ref,cur,subset=moving)) for name,ref in comp.items()}
    (a.out/'paired_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with gzip.open(a.out/'source_metrics.json.gz','wt') as f:json.dump(dict(correlated=runs,controls=controls),f,separators=(',',':'))
if __name__=='__main__':main()
