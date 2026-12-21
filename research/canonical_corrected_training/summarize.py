"""Summarize paired native results and predeclared development gates."""
import json,re
from pathlib import Path
from .evaluate import compare,read
OUT=Path(__file__).resolve().parent
def main():
    cfg=json.loads((OUT/'config.json').read_text());moving=set(cfg['moving_sources'])
    files=sorted((OUT/'results').glob('*_raw.json.gz'))
    if not files:return
    outcome=json.loads((OUT/'outcome.json').read_text()) if (OUT/'outcome.json').exists() else {}
    recon=[p for p in files if p.name.startswith('recon_')]
    ref=recon[-1] if recon else None
    results={}
    for path in files:
        phase=path.name.split('_')[0]
        baseline=recon[0] if phase=='recon' else ref
        for kind in ('raw','ema'):
            p=path.with_name(path.name.replace('_raw.','_'+kind+'.'))
            if not p.exists():continue
            a=read(baseline);b=read(p)
            all_=compare(a,b);mov=compare(a,b,moving)
            gates={}
            if phase=='physics':
                m=mov['metrics'];v=all_['metrics']
                gates=dict(stick_20_percent=v.get('stick_cm_s',{}).get('ratio',2)<=.8,
                    drift_improves=v.get('stick_episode_drift_cm',{}).get('difference',1)<0,
                    movement_preserved=all(.9<=m.get(k,{}).get('ratio',0)<=1.1 for k in ('root_speed_m_s','swing_speed_m_s')),
                    f1=v.get('contact_event_f1_100ms',{}).get('difference',-1)>=-.05,
                    timing=v.get('event_error_s',{}).get('difference',1)<=.05,
                    penetration=v.get('penetration_cm',{}).get('difference',1)<=.1,
                    text=v.get('text_cosine',{}).get('difference',-1)>=-.02)
            results[p.name]=dict(baseline=baseline.name,all=all_,moving=mov,gates=gates,
                development_pass=all(gates.values()) if gates else None)
    (OUT/'paired_summary.json').write_text(json.dumps(dict(outcome=outcome,comparisons=results),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
