"""Summaries of latent probes, contact interventions and archived native rollouts."""
import gzip,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import OUT,VARIANTS,ROOT
from .summarize import stat,load

def main():
    ld=[load(f) for f in sorted((OUT/'latent_direction_results').glob('*.json'))]
    latent={}
    for name in ('physical','movement_neutral_physical','root_reduction','stick_neutral_root_reduction'):
        for rms in (.01,.05):
            rows=[(r,next(x for x in r['rows'] if x['direction']==name and x['latent_rms']==rms)) for r in ld]
            latent[f'{name}_{rms}']={
                'physical_delta':stat([x['physical']-r['base_physical'] for r,x in rows]),
                'native_delta':stat([x['native_prediction_intervention']-r['base_native'] for r,x in rows]),
                'metric_delta':{k:stat([x['metrics'][k]-r['base_metrics'][k] for r,x in rows])
                    for k in ('root','relative','body','stick')}}
    nd=[load(f) for f in (OUT/'native_direction_results').glob('*.json')]
    native={}
    for v in VARIANTS:
        rows=[r for r in nd if r['variant']==v and r['mask']==1.]
        native[v]={k:dict(analytic=stat([r['directions'][k]['analytic'] for r in rows]),
            abs_fd_error=stat([abs(r['directions'][k]['analytic']-r['directions'][k]['finite_difference']) for r in rows]))
            for k in ('root_reduction','relative_reduction','coordination','movement_neutral_stick')}
    rr=[load(f) for f in (OUT/'response_results').glob('*.json')]
    response={}
    for v in VARIANTS:
        rows=[r for r in rr if r['variant']==v]
        response[v]={}
        for path in ('native_mask_half','native_mask_full','full_mask_xstart','physical_proxy'):
            response[v][path]={k:stat([r['responses'][path][k] for r in rows]) for k in ('shifted','side_swapped','slide_swapped')}
    generation={}
    canon=ROOT/'research/canonical_physics_continuation/results'
    for v in VARIANTS:
        step,kind=v.split('_')
        with gzip.open(canon/f'step_{step}_{kind}.json.gz','rt') as f:rows=json.load(f)['rows']
        gen=[r for r in rows if r['mode']=='correct']
        generation[v]={k:stat([r.get(k) for r in gen]) for k in
            ('root_speed_m_s','root_travel_m','swing_speed_m_s','body_speed_m_s','stick_cm_s',
             'stick_episode_drift_cm','contact_event_f1_100ms','event_error_s','penetration_cm')}
        resp=[r for r in rows if r['mode']=='response']
        generation[v]['response']={k:stat([r.get(k) for r in resp]) for k in ('shifted','side_swapped','slide_swapped')}
    for name,obj in [('latent_summary',latent),('native_direction_summary',native),('response_summary',response),('generation_summary',generation)]:
        (OUT/'results'/f'{name}.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    pathways=load(OUT/'results/pathway_summary.json')
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,key in zip(axes,('root_speed_m_s','swing_speed_m_s','stick_cm_s')):
        for path,label in [('native_teacher_masked_t25_mask1.0','native teacher'),
                            ('full_mask_xstart_t25_mask1.0','full-mask xstart'),
                            ('physical_ddim_proxy_t25_mask1.0','physical proxy')]:
            ax.plot(range(len(VARIANTS)),[pathways[v][path][key]['mean'] for v in VARIANTS],marker='o',label=label)
        ax.plot(range(len(VARIANTS)),[generation[v][key]['mean'] for v in VARIANTS],marker='s',label='native MAR')
        ax.set_xticks(range(len(VARIANTS)));ax.set_xticklabels(VARIANTS,rotation=35,ha='right');ax.set_title(key)
    axes[-1].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'figures/teacher_vs_generation.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
