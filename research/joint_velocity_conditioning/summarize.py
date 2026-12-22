"""Paired source bootstrap summaries and prespecified conditioning screens."""
import argparse,gzip,json,math
from pathlib import Path
import numpy as np

STEPS=('initial','projection_only','00025','00100','00250','00500','01000')
TM=('reconstruction_nll','native_mse','root_error_cm_s','relative_error_cm_s','stick_cm_s')
GM=('root_speed_m_s','root_travel_m','swing_speed_m_s','body_speed_m_s',
    'root_relative_body_speed_m_s','root_velocity_error_cm_s','relative_velocity_error_cm_s',
    'supplied_root_error_cm_s','stick_cm_s','stick_peak_cm','stick_excursion_rms_cm',
    'stick_pairwise_cm','stick_temporary_return_cm','stick_jitter_rms_cm','penetration_cm',
    'contact_event_f1_100ms','text_cosine','bone_length_sd_m')

def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def ci(x):
    x=np.asarray(x,dtype=float)
    if not len(x):return None
    ix=np.random.default_rng(91019).integers(len(x),size=(10000,len(x)))
    return dict(n=len(x),mean=float(x.mean()),ci95=np.quantile(x[ix].mean(1),[.025,.975]).tolist())

def pair(a,b,keys):
    ids=sorted(set(a)&set(b));out={}
    for k in keys:
        ii=[i for i in ids if a[i].get(k) is not None and b[i].get(k) is not None]
        if not ii:continue
        x=np.array([a[i][k] for i in ii]);y=np.array([b[i][k] for i in ii])
        out[k]=dict(baseline=float(x.mean()),current=float(y.mean()),difference=ci(y-x))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    result={'teacher':{},'generation':{}}
    for step in STEPS:
        path=a.run/f'teacher_{step}.json.gz'
        if not path.exists():continue
        data=read(path);result['teacher'][step]={}
        for t in data['timesteps']:
            rows=[r for r in data['rows'] if r['timestep']==t]
            by={kind:{r['source']:r for r in rows if r['condition']==kind}
                for kind in ('correct','zero','half','increased','shifted','other')}
            result['teacher'][step][str(t)]={kind:pair(by['correct'],by[kind],TM)
                for kind in by if kind!='correct'}
            for kind in by:
                if kind=='correct':continue
                result['teacher'][step][str(t)][kind]['direction_projection']=ci(
                    [r['direction']['projection'] for r in by[kind].values()
                     if r['direction']['projection'] is not None])
    gen={}
    for step in ('initial','projection_only','01000'):
        path=a.run/f'generation_{step}.json.gz'
        if not path.exists():continue
        data=read(path);by={}
        for mode in ('native','enforced'):
            by[mode]={kind:{r['source']:r for r in data['rows']
                if r['root_mode']==mode and r['condition']==kind}
                for kind in ('correct','zero','half','increased','shifted')}
        gen[step]=by
        out={}
        for mode,conditions in by.items():
            out[mode]={kind:pair(conditions['correct'],conditions[kind],GM)
                       for kind in conditions if kind!='correct'}
        out['response']={}
        for kind in ('zero','half','increased','shifted'):
            rr=[r for r in data['responses'] if r['condition']==kind]
            out['response'][kind]=dict(
                relative_change_cm_s=ci([r['relative_change_cm_s'] for r in rr]),
                relative_projection=ci([r['direction']['projection'] for r in rr
                                          if r['direction']['projection'] is not None]),
                relative_cosine=ci([r['direction']['cosine'] for r in rr if r['direction']['cosine'] is not None]),
                root_change_cm_s=ci([r['native_root_change_cm_s'] for r in rr]),
                root_projection=ci([r['native_root_direction']['projection'] for r in rr
                                    if r['native_root_direction']['projection'] is not None]))
        for kind in ('contact_shifted','contact_side_swapped'):
            out['response'][kind]=ci([r['contact_response'] for r in data['responses']
                if r['condition']==kind and r['contact_response'] is not None])
        out['enforced_vs_native']=pair(by['native']['correct'],by['enforced']['correct'],GM)
        result['generation'][step]=out
    result['checkpoint_comparisons']={}
    for baseline in ('initial','projection_only'):
        if baseline in gen and '01000' in gen:
            result['checkpoint_comparisons'][baseline]={mode:pair(gen[baseline][mode]['correct'],
                gen['01000'][mode]['correct'],GM) for mode in ('native','enforced')}
    if '01000' in gen:
        g=result['generation']['01000'];n=g['native'];response=g['response']
        z=n['zero']['relative_velocity_error_cm_s']['difference']
        shift=n['shifted']['relative_velocity_error_cm_s']['difference']
        proj=response['zero']['relative_projection']
        result['previous_gate']=dict(zero_minus_correct=z,shifted_minus_correct=shift,
            projection=proj,passed=bool(z['ci95'][0]>0 and shift['mean']>0 and proj and proj['ci95'][0]>0))
    (a.run/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
