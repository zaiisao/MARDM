"""Source-paired bootstrap summaries and preregistered decision."""
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def ci(x):
    x=np.array([v for v in x if v is not None and np.isfinite(v)],float)
    if not len(x):return dict(n=0,mean=None,ci95=None)
    r=np.random.default_rng(2026122104)
    boot=x[r.integers(len(x),size=(2000,len(x)))].mean(1)
    return dict(n=len(x),mean=float(x.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())
def paired(a,b,key):
    aa={r['source']:r.get(key) for r in a};bb={r['source']:r.get(key) for r in b}
    return ci([bb[k]-aa[k] for k in sorted(aa.keys()&bb.keys()) if aa[k] is not None and bb[k] is not None])
def main():
    n0=read(HERE/'native_00000.json');n1=read(HERE/'native_02000.json')
    t0=read(HERE/'teacher_00000.json');t1=read(HERE/'teacher_02000.json')
    keys=['contact_event_f1_100ms','event_error_s','stick_cm_s','stick_episode_drift_cm',
          'penetration_cm','contact_height_abs_cm','pitch_abs_error_rad','root_travel_m',
          'root_speed_m_s','swing_speed_m_s','body_speed_m_s','text_cosine','grounding_adherence']
    result={'native':{},'teacher':{},'decision':{}}
    for mode in sorted({r['mode'] for r in n0}):
        a=[r for r in n0 if r['mode']==mode];b=[r for r in n1 if r['mode']==mode]
        fields=sorted(set().union(*(r.keys() for r in a+b))-{'source','mode'})
        result['native'][mode]={k:dict(baseline=ci([r.get(k) for r in a]),candidate=ci([r.get(k) for r in b]),delta=paired(a,b,k)) for k in fields}
    ref={r['source']:r for r in n0 if r['mode']=='recorded'}
    for k in ('root_travel_m','swing_speed_m_s','body_speed_m_s'):
        def errors(rows):
            return [dict(source=r['source'],err=abs(r[k]-ref[r['source']][k])) for r in rows
                if r['mode']=='correct' and r.get(k) is not None and ref[r['source']].get(k) is not None]
        a,b=errors(n0),errors(n1)
        result['native']['movement_error_'+k]=dict(baseline=ci([r['err'] for r in a]),candidate=ci([r['err'] for r in b]),delta=paired(a,b,'err'))
    for ratio in (.5,1.):
        for t in (0,12,25,49):
            for mode in ('correct','shifted','side_swapped','slide_swapped'):
                select=lambda rows:[r for r in rows if r['ratio']==ratio and r['t']==t and r['mode']==mode]
                a,b=select(t0),select(t1)
                result['teacher'][f'{ratio}_{t}_{mode}']={k:dict(baseline=ci([r[k] for r in a]),candidate=ci([r[k] for r in b]),delta=paired(a,b,k)) for k in ('mse','latent_change','projection_change','adaln_change','foot_change_m','other_change_m')}
            # Correct-condition advantage against edited plans, matched by source.
            for mode in ('shifted','side_swapped','slide_swapped'):
                def adv(rows):
                    corr={r['source']:r['mse'] for r in rows if r['ratio']==ratio and r['t']==t and r['mode']=='correct'}
                    return [dict(source=r['source'],adv=r['mse']-corr[r['source']]) for r in rows if r['ratio']==ratio and r['t']==t and r['mode']==mode]
                a,b=adv(t0),adv(t1)
                result['teacher'][f'adv_{ratio}_{t}_{mode}']=dict(baseline=ci([r['adv'] for r in a]),candidate=ci([r['adv'] for r in b]),delta=paired(a,b,'adv'))
    n=result['native'];c=n['correct'];tim=n['response_shifted']['directional']['delta'];side=n['response_side_swapped']['directional']['delta']
    checks={}
    def check(name,value,condition):checks[name]=dict(value=value,pass_=bool(value is not None and condition(value)))
    f=c['contact_event_f1_100ms']['delta'];check('event_f1_delta',f['mean'],lambda x:x>=.05 and f['ci95'][0]>0)
    check('timing_response_delta',tim['mean'],lambda x:x>=.05 and tim['ci95'][0]>0)
    check('side_response_delta',side['mean'],lambda x:x>=.02)
    check('stick_speed_delta',c['stick_cm_s']['delta']['mean'],lambda x:x<=0)
    check('penetration_delta',c['penetration_cm']['delta']['mean'],lambda x:x<=1)
    check('text_cosine_delta',c['text_cosine']['delta']['mean'],lambda x:x>=-.03)
    for key in ('root_travel_m','swing_speed_m_s'):
        m=n['movement_error_'+key];base=m['baseline']['mean'];delta=m['delta']['mean']
        check('movement_error_'+key,delta,lambda x,base=base:base is not None and x<=.1*base)
    result['decision']=dict(checks=checks,verdict='supported' if all(x['pass_'] for x in checks.values()) else 'not supported by the preregistered gate')
    save(HERE/'paired_results.json',result)
    print(json.dumps(result['decision'],indent=2))
if __name__=='__main__':main()
