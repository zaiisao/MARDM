"""Pair teacher and native generation at the source level."""
import gzip,json
from .common import OUT,ROOT,VARIANTS
from .summarize import stat,load

def main():
    out={}
    base={}
    for v in VARIANTS:
        step,kind=v.split('_')
        with gzip.open(ROOT/f'research/canonical_physics_continuation/results/step_{step}_{kind}.json.gz','rt') as f:
            gen={r['source']:r for r in json.load(f)['rows'] if r['mode']=='correct'}
        out[v]={};groups={}
        for f in (OUT/'pathway_results').glob(v+'_*.json'):
            case=load(f)
            for r in case['rows']:
                key=f"{r['path']}_t{r['t']}_mask{r['mask']}"
                groups.setdefault(key,{})[case['source']]=r
        for key,rows in groups.items():
            out[v][key]={}
            for metric in ('root_speed_m_s','root_travel_m','swing_speed_m_s','body_speed_m_s',
                           'stick_cm_s','stick_episode_drift_cm','contact_event_f1_100ms'):
                dif=[gen[s][metric]-r[metric] for s,r in rows.items() if s in gen and
                     gen[s].get(metric) is not None and r.get(metric) is not None]
                out[v][key][metric]=stat(dif)
    (OUT/'results/generation_minus_teacher.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
