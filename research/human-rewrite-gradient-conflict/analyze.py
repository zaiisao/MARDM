"""Produce a compact scientific summary from completed matched milestones."""
import argparse,json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ARMS=['control','c_0.0001','c_0.001','c_0.01']
STEPS=[100,500,1000,5000]
BONES=[(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),
       (9,12),(12,15),(9,13),(13,16),(16,18),(18,20),(9,14),(14,17),(17,19),(19,21)]
KEYS=['sticking_cm_s','penetration_cm','airborne_clearance_cm','root_displacement_m',
      'root_travel_m','joint_speed_m_s','swing_speed_m_s','jerk_m_s3','bone_length_sd_m']
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    def complete(arm,step):
        return (a.root/arm/f'metrics_{step:04d}.json').exists() and (a.root/arm/f'grad_{step:04d}.json').exists()
    def failed(arm,step):
        f=a.root/arm/'failure.json'
        return f.exists() and json.loads(f.read_text())['failed_update']<=step
    steps=[s for s in STEPS if all(complete(x,s) or failed(x,s) for x in ARMS)]
    assert steps,'no common complete milestone'
    configs=[json.loads((a.root/x/'config.json').read_text()) for x in ARMS]
    assert len({x['init_sha256'] for x in configs})==1
    logs=[[json.loads(l) for l in (a.root/x/'training.jsonl').read_text().splitlines()] for x in ARMS]
    common=min(map(len,logs))
    for i in range(common):
        for key in ['step','data_sha256','indices_sha256','timestep_sha256']:
            assert len({x[i][key] for x in logs})==1,(i,key)
    gradrows=[];rows=[];pair=[];means={};grmeans={}
    for s in steps:
        means[s]={};grmeans[s]={};control=None;ref=None
        for arm in ARMS:
            if not complete(arm,s):continue
            with np.load(a.root/arm/f'generated_{s:04d}.npz') as f:
                world=f['world'];states=f['states'];geom=f['geometry'];lengths=f['lengths']
            if ref is None:ref=(states,geom)
            else:
                assert np.array_equal(states,ref[0]) and np.array_equal(geom,ref[1]),'contact plan mismatch'
            metrics=json.loads((a.root/arm/f'metrics_{s:04d}.json').read_text())
            for i,(row,n) in enumerate(zip(metrics,lengths)):
                w=world[i,:int(n)]
                bones=np.stack([np.linalg.norm(w[:,u]-w[:,v],axis=-1) for u,v in BONES],-1)
                row['jerk_m_s3']=float(np.linalg.norm(np.diff(w,n=3,axis=0)*8000,axis=-1).mean())
                row['bone_length_sd_m']=float(bones.std(axis=0).mean())
                rows.append(dict(step=s,arm=arm,prompt_index=i,**row))
            if control is None:control=metrics
            means[s][arm]={k:float(np.mean([r[k] for r in metrics if r[k] is not None]))
                if any(r[k] is not None for r in metrics) else None for k in KEYS}
            for k in KEYS:
                delta=[v[k]-b[k] for v,b in zip(metrics,control) if v[k] is not None and b[k] is not None]
                if not delta:continue
                x=np.array(delta);rng=np.random.default_rng(7321)
                boot=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
                pair.append(dict(step=s,arm=arm,metric=k,n=len(x),difference=float(x.mean()),
                    ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
            g=json.loads((a.root/arm/f'grad_{s:04d}.json').read_text())
            for v in g:
                gradrows.append(dict(step=s,arm=arm,batch=v['batch'],reconstruction=v['reconstruction'],
                    physical=v['physical'],recon_norm=v['reconstruction_gradient_norm'],
                    physics_norm=v['physical_gradient_norm'],cosine=v['cosine'],
                    ratio=v['physical_gradient_norm']/(v['reconstruction_gradient_norm']+1e-30),
                    **v['components']))
            grmeans[s][arm]=dict(cosine=float(np.mean([v['cosine'] for v in g])),
                negative_batches=sum(v['cosine']<0 for v in g),
                ratio=float(np.mean([v['physical_gradient_norm']/(v['reconstruction_gradient_norm']+1e-30) for v in g])))
    for name,records in [('gradients',gradrows),('generation',rows),('paired',pair)]:
        with (a.out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    (a.out/'matching.json').write_text(json.dumps(dict(initial_sha256=configs[0]['init_sha256'],
        matched_updates=common,completed_milestones=steps,contact_plans_equal=True,
        failures={x:json.loads((a.root/x/'failure.json').read_text()) for x in ARMS if (a.root/x/'failure.json').exists()}),indent=2)+'\n')
    (a.out/'aggregates.json').write_text(json.dumps(dict(generation=means,gradients=grmeans),indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(13,3.6))
    for arm in ARMS:
        for ax,key in zip(axes,['cosine','sticking_cm_s','root_travel_m']):
            vals=[grmeans[s][arm][key] if key=='cosine' else means[s][arm][key] for s in steps if arm in means[s]]
            ax.plot([s for s in steps if arm in means[s]],vals,marker='o',label=arm)
            ax.set_xscale('log');ax.set_xlabel('Updates');ax.set_title(key);ax.grid(alpha=.3)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(a.out/'progress.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
