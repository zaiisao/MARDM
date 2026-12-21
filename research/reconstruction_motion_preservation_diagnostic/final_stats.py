"""Compact statistical summaries for the final report."""
import json
from .common import OUT,VARIANTS
from .summarize import stat,load

def main():
    dest=OUT/'results'
    latent={}
    for fldr in ('latent_local_results','latent_direction_results'):
        rows=[load(p) for p in sorted((OUT/fldr).glob('*.json'))]
        if not rows:continue
        latent[fldr]={}
        for name in ('physical','movement_neutral_physical','root_reduction','stick_neutral_root_reduction'):
            for rms in sorted({r['latent_rms'] for r in rows[0]['rows']}):
                pairs=[(a,next(b for b in a['rows'] if b['direction']==name and b['latent_rms']==rms)) for a in rows]
                latent[fldr][f'{name}_{rms}']=dict(n=len(pairs),
                    improved=sum(b['physical']<a['base_physical'] for a,b in pairs),
                    physical_delta=stat([b['physical']-a['base_physical'] for a,b in pairs]),
                    native_delta=stat([b['native_prediction_intervention']-a['base_native'] for a,b in pairs]),
                    movement_delta={k:stat([b['metrics'][k]-a['base_metrics'][k] for a,b in pairs])
                        for k in ('root','relative','body','stick')})
    rows=[load(p) for p in (OUT/'direction_results').glob('*.json')]
    world={}
    for v in VARIANTS:
        rr=[r for r in rows if r['variant']==v and r['timestep']==25 and r['native_mask_ratio']==1.]
        world[v]={}
        for d in ('root_reduction','relative_reduction','coordination','movement_neutral_stick'):
            world[v][d]={k:stat([r['world_directions'][d][k]['analytic'] for r in rr])
                         for k in ('height','pitch','stick','slide','free')}
        errors=[abs(vv['analytic']-vv['finite_difference'])/(1+abs(vv['analytic']))
            for r in rr for ds in r['world_directions'].values() for k,vv in ds.items() if k!='metric_derivatives']
        world[v]['fd_relative_error']=stat(errors) # numerical checks, not source-level inference
    (dest/'local_and_world_summary.json').write_text(json.dumps(dict(latent=latent,world=world),indent=2)+'\n')
if __name__=='__main__':main()
