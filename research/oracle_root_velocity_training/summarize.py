"""Paired source bootstrap against archived native controls."""
import argparse,csv,gzip,json
from pathlib import Path
import numpy as np

ROOT=Path('research')
CONTROLS={
    'reconstruction':ROOT/'derived_nll_verification/reconstruction_control_results',
    'original_physics':ROOT/'derived_nll_verification/results',
    'independent_position':ROOT/'correlated_sticking/results/generation',
    'empirical_temporal':ROOT/'empirical_temporal_covariance/results/generation',
}
KEYS=('root_speed_m_s','root_travel_m','swing_speed_m_s','body_speed_m_s',
      'stick_cm_s','stick_velocity_rms_cm_s','oracle_stick_cm_s',
      'root_velocity_error_cm_s','relative_velocity_error_cm_s','stick_episode_drift_cm',
      'stick_peak_cm','stick_excursion_rms_cm','stick_pairwise_cm','stick_endpoint_cm',
      'stick_temporary_return_cm','stick_jitter_rms_cm','penetration_cm',
      'contact_event_f1_100ms','event_error_s','text_cosine','contact_height_abs_cm',
      'pitch_abs_error_rad','grounding_adherence','airborne_adherence','slide_cm_s')
ALIASES={'stick_peak_cm':'stick_excursion_cm','stick_endpoint_cm':'stick_net_cm',
         'stick_excursion_rms_cm':'stick_rms_displacement_cm',
         'stick_pairwise_cm':'stick_pairwise_max_cm',
         'stick_temporary_return_cm':'stick_return_distance_cm'}

def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def normalize(rows):
    for r in rows:
        for key,alias in ALIASES.items():
            if key not in r and alias in r:r[key]=r[alias]
        if ('stick_temporary_return_cm' not in r and r.get('stick_peak_cm') is not None
                and r.get('stick_endpoint_cm') is not None):
            r['stick_temporary_return_cm']=max(0.,r['stick_peak_cm']-r['stick_endpoint_cm'])
    return rows

def indexed(rows,root='native'):
    return {r['source']:r for r in normalize(rows) if r.get('mode')=='correct'
            and r.get('root_mode','native')==root}

def paired(a,b,allowed):
    result={}
    for k in KEYS:
        ids=[i for i in a if i in b and (allowed is None or i in allowed)
             and a[i].get(k,a[i].get(ALIASES.get(k,''))) is not None and b[i].get(k) is not None]
        if not ids:continue
        x=np.array([a[i].get(k,a[i].get(ALIASES.get(k,''))) for i in ids])
        y=np.array([b[i][k] for i in ids])
        rng=np.random.default_rng(91019)
        ix=rng.integers(len(ids),size=(10000,len(ids)))
        diff=(y-x)[ix].mean(axis=1)
        result[k]=dict(n=len(ids),baseline=float(x.mean()),current=float(y.mean()),
            difference=float((y-x).mean()),ci95=np.quantile(diff,[.025,.975]).tolist())
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();cfg=json.loads((a.run/'config.json').read_text())
    moving=set(cfg['moving_sources']);summary={};flat=[]
    # Archived enriched step-25 controls preserve comparable episode statistics.
    empirical=read(ROOT/'empirical_temporal_covariance/results/source_metrics.json.gz')
    independent=read(ROOT/'correlated_sticking/results/source_metrics.json.gz')
    for step in (0,1,5,10,25):
        for kind in ('raw','ema'):
            name=f'{step:05d}_{kind}.json.gz';path=a.run/name
            if not path.exists():continue
            data=read(path);native=indexed(data['rows']);sub=indexed(data['rows'],'oracle_root_substitution')
            base={'oracle_root_substitution_vs_native':(native,sub)}
            base['initial_native']=(indexed(read(a.run/'00000_raw.json.gz')['rows']),native)
            for label,directory in CONTROLS.items():
                cp=directory/name
                if step==0:cp=directory/'00000_raw.json.gz'
                if cp.exists():
                    old=indexed(read(cp)['rows'])
                    enriched=None
                    if step==25:
                        tag={'reconstruction':'reconstruction','original_physics':'original',
                             'independent_position':'previous'}.get(label)
                        if tag:enriched=empirical['controls'][tag+'_'+kind]
                    if label=='empirical_temporal' and f'{step:05d}_{kind}' in empirical['runs']:
                        enriched=empirical['runs'][f'{step:05d}_{kind}']
                    if label=='independent_position' and f'{step:05d}_{kind}' in independent['correlated']:
                        enriched=independent['correlated'][f'{step:05d}_{kind}']
                    if enriched is not None:
                        for source,r in indexed(enriched).items():
                            if source in old:old[source].update(r)
                    base[label]=(old,native)
            for label,(x,y) in base.items():
                for subset,ids in [('all',None),('moving',moving)]:
                    stats=paired(x,y,ids)
                    summary[f'{step:05d}_{kind}/{label}/{subset}']=stats
                    for metric,v in stats.items():
                        flat.append(dict(step=step,weights=kind,comparison=label,subset=subset,
                            metric=metric,n=v['n'],baseline=v['baseline'],current=v['current'],
                            difference=v['difference'],ci_low=v['ci95'][0],ci_high=v['ci95'][1]))
    a.out.mkdir(parents=True,exist_ok=True)
    with gzip.open(a.out/'paired.json.gz','wt') as f:json.dump(summary,f,allow_nan=False)
    with gzip.open(a.out/'paired.csv.gz','wt',newline='') as f:
        if flat:
            w=csv.DictWriter(f,fieldnames=flat[0].keys());w.writeheader();w.writerows(flat)
if __name__=='__main__':main()
