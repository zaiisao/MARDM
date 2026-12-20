"""Source-clustered summaries of frozen posterior diagnostics."""
import json,gzip,os
from collections import defaultdict
from pathlib import Path
import numpy as np
OUT=Path(__file__).parent
if os.environ.get("POSTERIOR_EXPANDED")=="1":OUT=OUT/"expanded"
def ratio(rows,fn):
    # Aggregate feet and fitted seeds within canonical source, then bootstrap.
    groups=defaultdict(lambda:np.zeros(2))
    for r in rows:
        num,den=fn(r);groups[r['source'].removeprefix('M')]+=np.array([num,den])
    a=np.array(list(groups.values()));total=a.sum(0)
    if total[1]<=0:return dict(value=None,ci95=None,weight=0)
    rng=np.random.default_rng(222);idx=rng.integers(len(a),size=(2000,len(a)))
    b=a[idx].sum(1);v=b[b[:,1]>0,0]/b[b[:,1]>0,1]
    return dict(value=float(total[0]/total[1]),ci95=np.quantile(v,[.025,.975]).tolist(),
                weight=float(total[1]))
def meanq(r,path):
    v=r
    for k in path:v=v[k]
    if v['mean'] is None:return 0,0
    return v['mean']*v['weight'],v['weight']
def summarize(rows):
    out={'sources':len(set(r['source'].removeprefix('M') for r in rows)),
         'foot_evaluations':len(rows),'frames':sum(r['frames'] for r in rows),'edge':{},'thresholds':{},'proxy':{},'gradients':{},'windows':{}}
    for c in ('STICK','SLIDE','FREE'):
        ec=lambda r:r['edge_class'][c]
        out['edge'][c]=dict(speed_cm_s=ratio(rows,lambda r:meanq(r,['edge_class',c,'speed_cm_s'])),
            grounded_fraction=ratio(rows,lambda r:(ec(r)['grounded_weight'],r['frames']-1)),
            stationary_le2_given_grounded=ratio(rows,lambda r:(ec(r)['stationary_le2_weight'],ec(r)['grounded_weight'])),
            moving_gt20_given_grounded=ratio(rows,lambda r:(ec(r)['moving_gt20_weight'],ec(r)['grounded_weight'])))
        for t in (1,2,5,10,20):
            out['edge'][c][f'above_{t}']=ratio(rows,lambda r:(ec(r)['speed_cm_s']['weight']*ec(r)['above_cm_s'][str(t)],ec(r)['speed_cm_s']['weight']))
    for p in (1,2):
      for t in (1,2,5,10,20):
        k=f'point{p}_{t}'
        def get(r):return r['thresholds'][k]
        out['thresholds'][k]=dict(stick_probability_slow=ratio(rows,lambda r:(get(r)['stick_probability_slow']*get(r)['slow_weight'],get(r)['slow_weight'])),
            stick_probability_fast=ratio(rows,lambda r:(get(r)['stick_probability_fast']*get(r)['fast_weight'],get(r)['fast_weight'])),
            slow_accuracy=ratio(rows,lambda r:(get(r)['slow_correct'],get(r)['slow_weight'])),
            fast_accuracy=ratio(rows,lambda r:(get(r)['fast_correct'],get(r)['fast_weight'])))
    for k in rows[0]['proxy']:
        out['proxy'][k]=dict(slow_accuracy=ratio(rows,lambda r:(r['proxy'][k]['slow_correct'],r['proxy'][k]['slow'])),
          fast_accuracy=ratio(rows,lambda r:(r['proxy'][k]['fast_correct'],r['proxy'][k]['fast'])))
    for k in ('frame','STICK','SLIDE','FREE','STICK_gt5','STICK_gt10','STICK_gt20'):
        out['gradients'][k]=dict(nll_per_foot=ratio(rows,lambda r:(r['gradients'][k]['nll'],1)),
          dilation_per_frame=ratio(rows,lambda r:(r['gradients'][k]['dilation_derivative'],r['frames'])),
          norm_per_foot=ratio(rows,lambda r:(r['gradients'][k]['coordinate_gradient_norm'],1)))
    for k in rows[0]['windows']:
        sub=[r for r in rows if k in r['windows']]
        out['windows'][k]={metric:ratio(sub,lambda r:meanq(r,['windows',k,metric]))
            for metric in ('stick_acc_cm','slide_acc_cm','stick_net_cm','slide_net_cm')}
    out['persistent_stick']={}
    for k in ('100','200','500'):
        sub=[r for r in rows if k in r['persistent_stick']]
        if not sub:continue
        out['persistent_stick'][k]={m:ratio(sub,lambda r:meanq(r,['persistent_stick',k,m])) for m in ('acc_cm','net_cm')}
        out['persistent_stick'][k]['above_fraction']={str(t):ratio(sub,lambda r:(
            r['persistent_stick'][k]['above_cm_s'][str(t)],r['persistent_stick'][k]['acc_cm']['weight'])) for t in (1,2,5,10,20)}
    out['sampled']={k:ratio(rows,lambda r:(r['sampled'][k],1)) for k in ('stick_fraction','stick_above_5','stick_above_20')}
    out['velocity_only_ground_tv']=ratio(rows,lambda r:(r['velocity_only_ground_tv'],1))
    out['release_region_fraction']=ratio(rows,lambda r:(r['release']['region_change_weight'],r['release']['grounded_edge_weight']))
    return out
def main():
    raw=json.load(gzip.open(OUT/'cases.json.gz','rt'))
    out={'method':'Pooled posterior-weighted edges/frames; paired canonical-source bootstrap, 2000 draws. Seeds are repeated measures. CIs condition on fitted checkpoints.',
      'stages':{},'by_seed':{},'categories':{}}
    for stage in (1,2):
        rows=[r for seed in (3407,3408,3409) for r in raw[f'{seed}_stage{stage}']]
        out['stages'][str(stage)]=summarize(rows)
        for seed in (3407,3408,3409):
            out['by_seed'][f'{seed}_stage{stage}']=summarize(raw[f'{seed}_stage{stage}'])
        for cat in sorted(set(c for r in rows for c in r['categories'])):
            sub=[r for r in rows if cat in r['categories']]
            # Categories are overlapping caption tags, not verified action labels.
            out['categories'][f'{stage}_{cat}']=summarize(sub)
    (OUT/'SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
