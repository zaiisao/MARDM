"""Paired summary for the fixed nine-prompt A/B generated-motion panels."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

A='reconstruction'
B='physics_c_0.0003890523122530724'
STEPS=[0,100,500,1000,2000,5000]
METRICS=['sticking_cm_s','sticking_interval_mean_net_cm','sticking_high_frequency_velocity_rms_cm_s',
         'penetration_cm','airborne_clearance_cm','airborne_ankle_toe_speed_m_s',
         'root_displacement_m','root_travel_m','root_speed_m_s','sustained_root_speed_m_s',
         'high_frequency_root_velocity_rms_m_s','joint_speed_m_s','root_relative_joint_speed_m_s',
         'root_relative_joint_rom_m','swing_speed_m_s','jerk_m_s3','bone_length_sd_m']
REFERENCE_PROMPTS={0:'walking',1:'running',4:'jumping',5:'dancing',8:'stationary'}
REFERENCE_METRICS=['root_speed_m_s','root_relative_joint_speed_m_s','root_relative_joint_rom_m']

def mean_defined(rows,key):
    v=[x[key] for x in rows if x.get(key) is not None and np.isfinite(x[key])]
    return float(np.mean(v)) if v else None

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    arms=[A,B]; configs=[json.loads((a.root/x/'config.json').read_text()) for x in arms]
    if len({x['init_sha256'] for x in configs})!=1:raise RuntimeError('initial states do not match')
    logs=[[json.loads(x) for x in (a.root/arm/'training.jsonl').read_text().splitlines()] for arm in arms]
    common=min(len(x) for x in logs)
    for i in range(common):
        for key in ('step','indices_sha256','data_sha256','timestep_sha256'):
            if logs[0][i][key]!=logs[1][i][key]:raise RuntimeError(f'RNG/data mismatch at row {i}: {key}')
    training_rows=[]
    for i in range(common):
        for arm,log in zip(arms,logs):training_rows.append(dict(arm=arm,**log[i]))
    done=[];rows=[];paired=[];reference_rows=[];aggregates={}
    reference=json.loads((a.out/'ground_truth_distribution.json').read_text())['caption_keyword_groups']
    for step in STEPS:
        if not all((a.root/arm/f'metrics_{step:04d}.json').exists() for arm in arms):continue
        arrays={};metrics={}
        for arm in arms:
            with np.load(a.root/arm/f'generated_{step:04d}.npz') as z:
                arrays[arm]=(z['world'].copy(),z['states'].copy(),z['geometry'].copy(),z['lengths'].copy())
            metrics[arm]=json.loads((a.root/arm/f'metrics_{step:04d}.json').read_text())
        for k in (1,2):
            if not np.array_equal(arrays[A][k],arrays[B][k]):raise RuntimeError('contact states or geometry differ')
        for arm in arms:
            world,lengths=arrays[arm][0],arrays[arm][3]
            for i,(r,n) in enumerate(zip(metrics[arm],lengths)):
                w=world[i,:int(n)]
                lengths_b=np.stack([np.linalg.norm(w[:,u]-w[:,v],axis=-1) for u,v in
                    [(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),
                     (9,12),(12,15),(9,13),(13,16),(16,18),(18,20),(9,14),(14,17),(17,19),(19,21)]],-1)
                r['jerk_m_s3']=float(np.linalg.norm(np.diff(w,n=3,axis=0)*8000,axis=-1).mean()) if len(w)>3 else None
                r['bone_length_sd_m']=float(lengths_b.std(axis=0).mean())
                rows.append(dict(step=step,arm=arm,prompt_index=i,**r))
                if i in REFERENCE_PROMPTS:
                    group=REFERENCE_PROMPTS[i]
                    for metric in REFERENCE_METRICS:
                        reference_rows.append(dict(step=step,arm=arm,prompt=r['prompt'],
                            reference_group=group,metric=metric,generated_value=r[metric],
                            gt_n=reference[group][metric]['n'],gt_median=reference[group][metric]['median'],
                            gt_p05=reference[group][metric]['p05'],gt_p95=reference[group][metric]['p95']))
        aggregates[step]={}
        for arm in arms:aggregates[step][arm]={k:mean_defined(metrics[arm],k) for k in METRICS}
        for key in METRICS:
            pair=[(x.get(key),y.get(key)) for x,y in zip(metrics[B],metrics[A])
                  if x.get(key) is not None and y.get(key) is not None]
            if not pair:continue
            d=np.asarray([x-y for x,y in pair],dtype=np.float64)
            rng=np.random.default_rng(7321+step)
            boot=d[rng.integers(0,len(d),(20000,len(d)))].mean(1)
            paired.append(dict(step=step,metric=key,n=len(d),difference_B_minus_A=float(d.mean()),
                               ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
        done.append(step)
    for name,data in [('prompt_metrics',rows),('paired_differences',paired)]:
        if data:
            with (a.out/f'{name}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    if reference_rows:
        with (a.out/'action_reference_comparison.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(reference_rows[0]));w.writeheader();w.writerows(reference_rows)
    if training_rows:
        flat=[{k:(json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v)
               for k,v in row.items()} for row in training_rows]
        with (a.out/'training_losses.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    out=dict(initial_sha256=configs[0]['init_sha256'],matched_updates=common,completed_generation_steps=done,
             contact_states_and_geometry_equal=True,aggregates=aggregates)
    (a.out/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    quality={}
    for step in done:
        quality[step]={}
        for arm in arms:
            f=a.root/arm/f'quality_{step:04d}.json'
            if f.exists():quality[step][arm]=json.loads(f.read_text())['values']
    (a.out/'quality.json').write_text(json.dumps(quality,indent=2)+'\n')
    fig,ax=plt.subplots(2,3,figsize=(13,7))
    for arm,label,color in [(A,'Reconstruction only','#2b6cb0'),(B,'Physics','#c05621')]:
        for axis,key in zip(ax.ravel(),['sticking_cm_s','root_travel_m','sustained_root_speed_m_s',
                                        'high_frequency_root_velocity_rms_m_s','root_relative_joint_rom_m','penetration_cm']):
            xs=[s for s in done if aggregates[s][arm].get(key) is not None]
            ys=[aggregates[s][arm][key] for s in xs]
            axis.plot(xs,ys,marker='o',label=label,color=color)
            axis.set_xscale('symlog',linthresh=100);axis.set_xlabel('Updates');axis.set_title(key);axis.grid(alpha=.25)
    ax[0,0].legend();fig.tight_layout();fig.savefig(a.out/'physical_progress.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for arm,label,color in [(A,'Reconstruction only','#2b6cb0'),(B,'Physics','#c05621')]:
        j=0 if arm==A else 1;x=logs[j][:common]
        axes[0].plot([r['step'] for r in x],[r['reconstruction'] for r in x],label=label,color=color,alpha=.85)
        axes[1].plot([r['step'] for r in x],[r['physical'] for r in x],label=label,color=color,alpha=.85)
    for axis,title in zip(axes,['Reconstruction objective','Physical NLL diagnostic (c-specific)']):
        axis.set_xlabel('Updates');axis.set_title(title);axis.grid(alpha=.25)
    axes[0].legend();fig.tight_layout();fig.savefig(a.out/'training_progress.png',dpi=160);plt.close(fig)
    print(json.dumps({'steps':done,'matched_updates':common,'output':str(a.out)},indent=2))

if __name__=='__main__':main()
