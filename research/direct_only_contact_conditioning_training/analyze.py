"""Four-way paired analysis with primary B-D and secondary C-D contrasts."""
import gzip,json
from pathlib import Path
import numpy as np
from research.direct_denoiser_contact_conditioning.analyze import ci,paired,read,save
from research.direct_only_contact_conditioning_training.train import HERE,STORE,SOURCE_STORE,SOURCE_HERE

ZERO=HERE.parent/'direct_only_contact_conditioning'
ZERO_STORE=Path('/disk1/jaehoon/direct_only_contact_20261222')
LABELS=('A','B','C','D')
def load_stage(stage):
    return dict(A=read(SOURCE_HERE/f'{stage}_00000.json'),B=read(SOURCE_HERE/f'{stage}_02000.json'),
                C=read(ZERO/f'{stage}_02000.json'),D=read(HERE/f'{stage}_02000.json'))
def compare(groups,keys):
    return {k:dict(**{name:ci([r.get(k) for r in rows]) for name,rows in groups.items()},
        contrasts={name+'_to_D':paired(groups[name],groups['D'],k) for name in ('A','B','C')}) for k in keys}
def joints():
    panel=read(HERE/'panel_manifest.json')['rows'];out={k:[] for k in LABELS}
    foot_excluded=[i for i in range(22) if i not in (0,7,8,10,11)]
    upper=[3,6,9,12,13,14,15,16,17,18,19,20,21]
    for start in range(0,len(panel),4):
        fn=f'step_02000_{start:03d}.npz'
        b=np.load(SOURCE_STORE/'generation'/fn)
        arrays=dict(A=np.load(STORE/'mar_only'/f'step_00000_{start:03d}.npz'),B=b,
                    C=np.load(ZERO_STORE/'generation'/fn),D=np.load(STORE/'generation'/fn))
        for name,arr in arrays.items():
            for k in ('states','lengths'):
                if not np.array_equal(arr[k],b[k]):raise ValueError(f'{name} {start} unmatched {k}')
        for j,L in enumerate(b['lengths']):
            ref=b['reference'][j,:L]
            for name,arr in arrays.items():
                w=arr['world'][j,:L];row=dict(source=panel[start+j]['source'])
                for tag,idx in [('unrelated',foot_excluded),('upper',upper)]:
                    v=np.diff(w[:,idx]-w[:,0:1],axis=0)*20
                    rv=np.diff(ref[:,idx]-ref[:,0:1],axis=0)*20
                    row[tag+'_speed_m_s']=float(np.linalg.norm(v,axis=-1).mean())
                    row[tag+'_velocity_error_m_s']=float(np.linalg.norm(v-rv,axis=-1).mean())
                out[name].append(row)
    return out
def main():
    native=load_stage('native');teacher=load_stage('teacher')
    result=dict(native={},teacher={},joints={},learning={});diffs={}
    for mode in sorted({r['mode'] for r in native['D']}):
        g={k:[r for r in rows if r['mode']==mode] for k,rows in native.items()}
        keys=sorted(set().union(*(r.keys() for rows in g.values() for r in rows))-{'source','mode'})
        result['native'][mode]=compare(g,keys)
        maps={k:{r['source']:r for r in rows} for k,rows in g.items()}
        diffs[mode]=[dict(source=src,**{a+'_to_D':{key:maps['D'][src][key]-maps[a][src][key] for key in keys
                    if maps['D'][src].get(key) is not None and maps[a][src].get(key) is not None}
                    for a in ('A','B','C')}) for src in sorted(set.intersection(*(set(v) for v in maps.values())))]
    for ratio in (.5,1.):
        for t in (0,12,25,49):
            for mode in ('correct','shifted','side_swapped','slide_swapped'):
                g={k:[r for r in rows if r['ratio']==ratio and r['t']==t and r['mode']==mode] for k,rows in teacher.items()}
                keys=('mse','latent_change','projection_change','adaln_change','foot_change_m','other_change_m')
                result['teacher'][f'{ratio}_{t}_{mode}']=compare(g,keys)
            for mode in ('shifted','side_swapped','slide_swapped'):
                g={}
                for name,rows in teacher.items():
                    ref={r['source']:r['mse'] for r in rows if r['ratio']==ratio and r['t']==t and r['mode']=='correct'}
                    g[name]=[dict(source=r['source'],adv=r['mse']-ref[r['source']]) for r in rows if r['ratio']==ratio and r['t']==t and r['mode']==mode]
                result['teacher'][f'adv_{ratio}_{t}_{mode}']=compare(g,['adv'])['adv']
    j=joints();result['joints']=compare(j,sorted(set(j['D'][0])-{'source'}))
    save(HERE/'joint_per_source.json',j)
    def source_diffs(groups,fields):
        maps={k:{r['source']:r for r in rows} for k,rows in groups.items()}
        return [dict(source=src,**{k+'_to_D':{f:maps['D'][src][f]-maps[k][src][f] for f in fields
            if maps['D'][src].get(f) is not None and maps[k][src].get(f) is not None}
            for k in ('A','B','C')}) for src in sorted(set.intersection(*(set(v) for v in maps.values())))]
    joint_fields=sorted(set(j['D'][0])-{'source'})
    teacher_fields=('mse','latent_change','projection_change','adaln_change','foot_change_m','other_change_m')
    all_diffs=dict(native=diffs,joints=source_diffs(j,joint_fields),teacher={})
    for ratio in (.5,1.):
        for t in (0,12,25,49):
            for mode in ('correct','shifted','side_swapped','slide_swapped'):
                groups={k:[r for r in rows if r['ratio']==ratio and r['t']==t and r['mode']==mode] for k,rows in teacher.items()}
                all_diffs['teacher'][f'{ratio}_{t}_{mode}']=source_diffs(groups,teacher_fields)
    with gzip.open(HERE/'paired_per_source.json.gz','wt') as f:json.dump(all_diffs,f,separators=(',',':'),allow_nan=False)
    for step in (0,100,500,1000,2000):
        rows=read(HERE/f'teacher_{step:05d}.json')
        result['learning'][str(step)]={}
        for t in (0,12,25,49):
            sel=[r for r in rows if r['ratio']==1. and r['t']==t]
            result['learning'][str(step)][str(t)]={mode:ci([r['mse'] for r in sel if r['mode']==mode]) for mode in ('correct','shifted','side_swapped','slide_swapped')}
    for step in (1000,2000):
        rows=read(HERE/f'native_{step:05d}.json')
        result['learning'][str(step)]['native']={mode:{k:ci([r.get(k) for r in rows if r['mode']==mode])
          for k in ('contact_event_f1_100ms','event_error_s','stick_cm_s','stick_episode_drift_cm','penetration_cm','root_travel_m','swing_speed_m_s','text_cosine','directional')
          if any(r.get(k) is not None for r in rows if r['mode']==mode)}
          for mode in ('correct','response_shifted','response_side_swapped','response_slide_swapped')}
    mid=read(HERE/'native_01000.json')
    result['learning']['native_1000_to_2000']={mode:{k:paired([r for r in mid if r['mode']==mode],[r for r in native['D'] if r['mode']==mode],k)
       for k in ('contact_event_f1_100ms','event_error_s','stick_cm_s','stick_episode_drift_cm','penetration_cm','root_travel_m','swing_speed_m_s','text_cosine','directional')}
       for mode in ('correct','response_shifted','response_side_swapped','response_slide_swapped')}
    save(HERE/'paired_results.json',result)
    for k in ('contact_event_f1_100ms','event_error_s','stick_cm_s','stick_episode_drift_cm','penetration_cm','root_travel_m','swing_speed_m_s','text_cosine'):
        print(k,result['native']['correct'][k],flush=True)
if __name__=='__main__':main()
