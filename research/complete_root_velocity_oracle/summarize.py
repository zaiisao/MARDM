"""Source-paired bootstrap summaries of native and enforced views."""
import argparse,gzip,json,re
from pathlib import Path
import numpy as np
from research.upstream_aligned_continuation.run import PANEL

KEYS=('root_speed_m_s','root_travel_m','swing_speed_m_s','body_speed_m_s',
    'root_relative_body_speed_m_s','root_velocity_error_cm_s','relative_velocity_error_cm_s',
    'stick_cm_s','stick_velocity_rms_cm_s','stick_episode_drift_cm','stick_peak_cm',
    'stick_excursion_rms_cm','stick_pairwise_cm','stick_endpoint_cm','stick_temporary_return_cm',
    'stick_jitter_rms_cm','stick_lowpass_excursion_cm','penetration_cm','contact_event_f1_100ms',
    'event_error_s','text_cosine','bone_length_sd_m','contact_boundary_relative_speed_m_s')

def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def paired(a,b,allowed):
    result={}
    for k in KEYS:
        ids=[i for i in a if i in b and (allowed is None or i in allowed)
             and a[i].get(k) is not None and b[i].get(k) is not None]
        if not ids:continue
        x=np.array([a[i][k] for i in ids]);y=np.array([b[i][k] for i in ids])
        rng=np.random.default_rng(91019);ix=rng.integers(len(ids),size=(10000,len(ids)))
        result[k]=dict(n=len(ids),baseline=float(x.mean()),current=float(y.mean()),
            difference=float((y-x).mean()),ci95=np.quantile((y-x)[ix].mean(1),[.025,.975]).tolist())
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    moving={r['source'] for r in json.loads(PANEL.read_text())['rows']
        if re.search(r'walk|run|jog|jump|hop|slide|shuffle|dance|stroll|turn',r['caption'],re.I)}
    initial=read(a.run/'initial.json.gz');adapted=read(a.run/'adapted.json.gz')
    def index(obj,kind):return {r['source']:r for r in obj['rows'] if r['root_mode']==kind}
    pairs={'initial_enforced_vs_native':(index(initial,'native'),index(initial,'enforced')),
           'adapted_enforced_vs_native':(index(adapted,'native'),index(adapted,'enforced'))}
    for kind in ('native','enforced'):
        pairs['adapted_vs_initial_'+kind]=(index(initial,kind),index(adapted,kind))
    summary={k:{'all':paired(x,y,None),'moving':paired(x,y,moving)} for k,(x,y) in pairs.items()}
    (a.run/'paired_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
