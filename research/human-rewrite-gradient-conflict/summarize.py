"""Summarize matched checkpoint audits and paired prompt metrics."""
import argparse,csv,json
from pathlib import Path
import numpy as np
ARMS=['control','c_0.0001','c_0.001','c_0.01']
STEPS=[100,500,1000,5000]
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    configs={arm:json.loads((a.root/arm/'config.json').read_text()) for arm in ARMS}
    assert len({v['init_sha256'] for v in configs.values()})==1,'initialization mismatch'
    logs={arm:[json.loads(x) for x in (a.root/arm/'training.jsonl').read_text().splitlines()] for arm in ARMS}
    common=min(map(len,logs.values()))
    for i in range(common):
        for field in ('step','data_sha256','indices_sha256','timestep_sha256'):
            assert len({logs[arm][i][field] for arm in ARMS})==1,(i,field)
    gradients=[];metrics=[];paired=[]
    for step in STEPS:
        control=json.loads((a.root/'control'/f'metrics_{step:04d}.json').read_text())
        for arm in ARMS:
            audit=json.loads((a.root/arm/f'grad_{step:04d}.json').read_text())
            for row in audit:
                gradients.append(dict(arm=arm,step=step,batch=row['batch'],
                    reconstruction=row['reconstruction'],physical=row['physical'],
                    reconstruction_gradient_norm=row['reconstruction_gradient_norm'],
                    physical_gradient_norm=row['physical_gradient_norm'],
                    cosine=row['cosine'],**row['components']))
            vals=json.loads((a.root/arm/f'metrics_{step:04d}.json').read_text())
            for v in vals:metrics.append(dict(arm=arm,step=step,**v))
            for k in ('sticking_cm_s','penetration_cm','airborne_clearance_cm','root_displacement_m',
                      'root_travel_m','joint_speed_m_s','swing_speed_m_s'):
                ds=[v[k]-b[k] for v,b in zip(vals,control) if v[k] is not None and b[k] is not None]
                if not ds:continue
                x=np.array(ds);rng=np.random.default_rng(7321)
                boot=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
                paired.append(dict(arm=arm,step=step,metric=k,n=len(x),mean_difference=float(x.mean()),
                    ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    for name,rows in [('gradient_batches',gradients),('generation_per_prompt',metrics),('paired_vs_control',paired)]:
        with (a.out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (a.out/'matching.json').write_text(json.dumps(dict(initialization_sha256=configs['control']['init_sha256'],
        matched_updates=common,configs=configs),indent=2)+'\n')
if __name__=='__main__':main()
