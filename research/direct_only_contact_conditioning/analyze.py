"""Paired dual-pathway versus direct-only comparison."""
from pathlib import Path
import json
import numpy as np
from research.direct_denoiser_contact_conditioning.analyze import ci,paired,read,save
from research.direct_only_contact_conditioning.run import HERE,STORE,SOURCE_STORE
DUAL=HERE.parent/'direct_denoiser_contact_conditioning'
def joint_rows():
    panel=read(HERE/'panel_manifest.json')['rows'];a=[];b=[];diff=[]
    # Exclude ankles and toes from the unrelated-joint set.
    joints=[i for i in range(22) if i not in (0,7,8,10,11)]
    upper=[3,6,9,12,13,14,15,16,17,18,19,20,21]
    for start in range(0,len(panel),4):
        file=f'step_02000_{start:03d}.npz'
        old=np.load(SOURCE_STORE/'generation'/file);new=np.load(STORE/'generation'/file)
        for k in ('states','lengths','reference','shifted','swapped'):
            if not np.array_equal(old[k],new[k]):raise ValueError(f'Unmatched {file} {k}')
        for j,L in enumerate(old['lengths']):
            ref=old['reference'][j,:L];x=old['world'][j,:L];y=new['world'][j,:L]
            src=panel[start+j]['source']
            def stats(w):
                r={}
                for name,ix in [('unrelated',joints),('upper',upper)]:
                    rel=w[:,ix]-w[:,0:1];rr=ref[:,ix]-ref[:,0:1]
                    v=np.diff(rel,axis=0)*20;rv=np.diff(rr,axis=0)*20
                    r[name+'_relative_speed_m_s']=float(np.linalg.norm(v,axis=-1).mean())
                    r[name+'_velocity_error_m_s']=float(np.linalg.norm(v-rv,axis=-1).mean())
                return dict(source=src,**r)
            a.append(stats(x));b.append(stats(y))
            delta=(y[:,joints]-y[:,0:1])-(x[:,joints]-x[:,0:1])
            diff.append(dict(source=src,unrelated_relative_position_rms_m=float(np.sqrt(np.mean(delta**2)))))
    return a,b,diff
def main():
    result={'native':{},'teacher':{},'joints':{}}
    old=read(DUAL/'native_02000.json');new=read(HERE/'native_02000.json')
    for mode in sorted({r['mode'] for r in old+new}):
        a=[r for r in old if r['mode']==mode];b=[r for r in new if r['mode']==mode]
        fields=sorted(set().union(*(r.keys() for r in a+b))-{'source','mode'})
        result['native'][mode]={k:dict(dual=ci([r.get(k) for r in a]),direct_only=ci([r.get(k) for r in b]),delta=paired(a,b,k)) for k in fields}
    ref={r['source']:r for r in old if r['mode']=='recorded'}
    for k in ('root_travel_m','swing_speed_m_s','body_speed_m_s'):
        def err(rows):
            return [dict(source=r['source'],err=abs(r[k]-ref[r['source']][k])) for r in rows
                    if r['mode']=='correct' and r.get(k) is not None and ref[r['source']].get(k) is not None]
        a,b=err(old),err(new)
        result['native']['movement_error_'+k]=dict(dual=ci([r['err'] for r in a]),direct_only=ci([r['err'] for r in b]),delta=paired(a,b,'err'))
    old=read(DUAL/'teacher_02000.json');new=read(HERE/'teacher_02000.json')
    for ratio in (.5,1.):
        for t in (0,12,25,49):
            for mode in ('correct','shifted','side_swapped','slide_swapped'):
                sel=lambda rows:[r for r in rows if r['ratio']==ratio and r['t']==t and r['mode']==mode]
                a,b=sel(old),sel(new)
                result['teacher'][f'{ratio}_{t}_{mode}']={k:dict(dual=ci([r[k] for r in a]),direct_only=ci([r[k] for r in b]),delta=paired(a,b,k))
                    for k in ('mse','latent_change','projection_change','adaln_change','foot_change_m','other_change_m')}
            for mode in ('shifted','side_swapped','slide_swapped'):
                def advantage(rows):
                    cor={r['source']:r['mse'] for r in rows if r['ratio']==ratio and r['t']==t and r['mode']=='correct'}
                    return [dict(source=r['source'],adv=r['mse']-cor[r['source']]) for r in rows if r['ratio']==ratio and r['t']==t and r['mode']==mode]
                a,b=advantage(old),advantage(new)
                result['teacher'][f'adv_{ratio}_{t}_{mode}']=dict(dual=ci([r['adv'] for r in a]),direct_only=ci([r['adv'] for r in b]),delta=paired(a,b,'adv'))
    a,b,diff=joint_rows()
    save(HERE/'joint_per_source.json',dict(dual=a,direct_only=b,paired_position_change=diff))
    for k in sorted(set(a[0])-{'source'}):
        result['joints'][k]=dict(dual=ci([r[k] for r in a]),direct_only=ci([r[k] for r in b]),delta=paired(a,b,k))
    result['joints']['unrelated_relative_position_rms_m']=ci([r['unrelated_relative_position_rms_m'] for r in diff])
    save(HERE/'paired_results.json',result)
    for k in ('contact_event_f1_100ms','event_error_s','stick_cm_s','stick_episode_drift_cm','penetration_cm','root_travel_m','swing_speed_m_s','text_cosine'):
        print(k,result['native']['correct'][k],flush=True)
    for k in ('response_shifted','response_side_swapped','response_slide_swapped'):
        print(k,result['native'][k]['directional'],flush=True)
if __name__=='__main__':main()
