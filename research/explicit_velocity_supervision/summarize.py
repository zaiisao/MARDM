"""Paired summaries for the explicit arm and archived conditioning controls."""
import argparse,json,gzip
from pathlib import Path
from research.joint_velocity_conditioning.summarize import ci,pair,GM,TM,read,STEPS

def generation_summary(data):
    out={};by={}
    for mode in ('native','enforced'):
        by[mode]={kind:{r['source']:r for r in data['rows'] if r['root_mode']==mode and r['condition']==kind}
                  for kind in ('correct','zero','half','increased','shifted')}
        out[mode]={kind:pair(by[mode]['correct'],by[mode][kind],GM)
                   for kind in by[mode] if kind!='correct'}
    out['response']={}
    for kind in ('zero','half','increased','shifted'):
        rows=[r for r in data['responses'] if r['condition']==kind]
        def vals(fn):return [v for r in rows if (v:=fn(r)) is not None]
        out['response'][kind]=dict(relative_change_cm_s=ci(vals(lambda r:r['relative_change_cm_s'])),
            relative_projection=ci(vals(lambda r:r['direction']['projection'])),
            relative_cosine=ci(vals(lambda r:r['direction']['cosine'])),
            root_change_cm_s=ci(vals(lambda r:r['native_root_change_cm_s'])),
            root_projection=ci(vals(lambda r:r['native_root_direction']['projection'])))
    for kind in ('contact_shifted','contact_side_swapped'):
        out['response'][kind]=ci([r['contact_response'] for r in data['responses']
            if r['condition']==kind and r['contact_response'] is not None])
    return out,by

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    result={'teacher':{},'generation':{},'checkpoint_comparisons':{}}
    gens={}
    for step in ('initial','00025','00100','00250','00500','01000','projection_only'):
        path=(Path('research/joint_velocity_conditioning/results') if step=='projection_only' else a.run)
        tp=path/f'teacher_{step}.json.gz'
        if tp.exists():
            data=read(tp);result['teacher'][step]={}
            for t in data['timesteps']:
                rows=[r for r in data['rows'] if r['timestep']==t]
                by={kind:{r['source']:r for r in rows if r['condition']==kind}
                    for kind in ('correct','zero','half','increased','shifted','other')}
                result['teacher'][step][str(t)]={}
                for kind in by:
                    if kind=='correct':continue
                    v=pair(by['correct'],by[kind],TM)
                    v['direction_projection']=ci([r['direction']['projection'] for r in by[kind].values()
                        if r['direction']['projection'] is not None])
                    result['teacher'][step][str(t)][kind]=v
        gp=path/f'generation_{step}.json.gz'
        if gp.exists():
            result['generation'][step],gens[step]=generation_summary(read(gp))
    old=Path('research/joint_velocity_conditioning/results/generation_01000.json.gz')
    if old.exists():_,gens['joint_reconstruction']=generation_summary(read(old))
    for base in ('initial','projection_only','joint_reconstruction'):
        if base in gens and '01000' in gens:
            result['checkpoint_comparisons'][base]={mode:pair(gens[base][mode]['correct'],
                gens['01000'][mode]['correct'],GM) for mode in ('native','enforced')}
    if '01000' in gens:
        g=result['generation']['01000'];z=g['native']['zero']['relative_velocity_error_cm_s']['difference']
        sh=g['native']['shifted']['relative_velocity_error_cm_s']['difference']
        pr=g['response']['zero']['relative_projection']
        result['previous_gate']=dict(zero_minus_correct=z,shifted_minus_correct=sh,projection=pr,
            passed=bool(z['ci95'][0]>0 and sh['mean']>0 and pr and pr['ci95'][0]>0))
    (a.run/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
