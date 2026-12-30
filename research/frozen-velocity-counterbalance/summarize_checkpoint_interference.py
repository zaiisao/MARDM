"""Summarize repeated native mixed-batch C2 attribution across frozen checkpoints."""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
DEFAULT_SERVER=Path('/disk2/janine/mardm_frozen_velocity_counterbalance/checkpoint_interference_trajectory')
ORIGINAL_POP=Path('/disk2/janine/mardm_frozen_velocity_counterbalance/population_reversal_trace/milestone3_foot')
MATURE=Path('/disk2/janine/mardm_mature_human_rewrite_20261225')
csv.field_size_limit(100_000_000)

def read(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)
def boot(rows,fn,seed=93612,n=4000):
    groups=defaultdict(list)
    for r in rows:
        try:v=float(fn(r))
        except (TypeError,ValueError):continue
        if math.isfinite(v):groups[str(r['source_id'])].append(v)
    if not groups:return (None,None,None)
    x=np.asarray([np.mean(v) for v in groups.values()]);rng=np.random.default_rng(seed)
    z=x[rng.integers(0,len(x),(n,len(x)))].mean(1)
    return float(x.mean()),float(np.quantile(z,.025)),float(np.quantile(z,.975))
def finite(x):
    try:return math.isfinite(float(x))
    except (TypeError,ValueError):return False
def f(r,k):return float(r[k])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--server',type=Path,default=DEFAULT_SERVER);ap.add_argument('--out',type=Path,default=ROOT/'results/checkpoint_interference_trajectory');ap.add_argument('--partial',action='store_true',help='summarize only checkpoint/batch replays already complete');a=ap.parse_args()
    checkpoint_rows=read(a.out/'checkpoint_inventory.csv')
    source_rows=[];input_checks=[];complete=[]
    # The update-zero raw generator weights are exactly equal between arms and are replayed once.
    configs=[('mature_shared',0),('mature_reconstruction',100),('mature_reconstruction',500),('mature_reconstruction',1000),('mature_reconstruction',2000),('mature_reconstruction',5000),('mature_physics',100),('mature_physics',500),('mature_physics',1000),('mature_physics',2000)]
    if a.partial:
        configs=[(arm,step) for arm,step in configs if all((a.server/arm/f'update_{step:04d}'/f'complete_{rep}.json').is_file() for rep in range(4))]
    for arm,step in configs:
        path=a.server/arm/f'update_{step:04d}'
        for rep in range(4):
            done=json.loads((path/f'complete_{rep}.json').read_text());src=json.loads((path/f'sources_{rep}.json').read_text())
            if done.get('checkpoint_update')!=step or not done.get('model_digest_unchanged') or not done.get('optimizer_state_unchanged'):
                raise RuntimeError(f'incomplete or non-restored replay: {path}, rep {rep}')
            old=json.loads((ORIGINAL_POP/f'sources_{rep}.json').read_text())
            same=(src['batch_sha256']==old['batch_sha256'] and src['source_indices']==old['source_indices'] and src['captions']==old['captions'] and src['lengths']==old['lengths'])
            input_checks.append({'arm':arm,'update':step,'replicate':rep,'split':src['split'],'matched_existing_batch':same,'batch_sha256':src['batch_sha256'],'checkpoint_sha256':done['checkpoint_sha256']})
            if not same:raise RuntimeError(f'input mismatch against original population batch: {path}, rep {rep}')
            complete.append({'arm':arm,'update':step,'replicate':rep,'split':src['split'],**done})
            for r in read(path/f'population_attribution_{rep}.csv'):
                r.update({'arm':arm,'update':step})
                r['speed_error_m_s']=abs(float(r['target_speed_m_s'])-float(r['reference_speed_m_s']))
                source_rows.append(r)
    write(a.out/'input_identity_checks.csv',input_checks)
    write(a.out/'completion_checks.csv',complete)
    write(a.out/'per_source_attribution.csv',source_rows)

    summary=[]
    group_keys=('arm','update','split','family','fixed_category')
    allkeys=sorted({tuple(r[k] for k in group_keys) for r in source_rows},key=lambda q:(q[0],int(q[1]),q[2],q[3],q[4]))
    for key in allkeys:
        arm,step,split,fam,cat=key;rows=[r for r in source_rows if tuple(r[k] for k in group_keys)==key]
        if cat=='near_stationary':continue
        own=lambda r:float(r['Q_C2_own_source'])>0
        full=lambda r:float(r['Q_C2_full'])>0
        harmful=lambda r:own(r) and not full(r)
        beneficial=lambda r:(not own(r)) and full(r)
        vals={'own_correct':boot(rows,lambda r:float(own(r)),8100+int(step)),
              'full_correct':boot(rows,lambda r:float(full(r)),8200+int(step)),
              'harmful_given_own_correct':boot([r for r in rows if own(r)],lambda r:float(not full(r)),8300+int(step)),
              'beneficial_given_own_wrong':boot([r for r in rows if not own(r)],lambda r:float(full(r)),8400+int(step)),
              'Q_own':boot(rows,lambda r:f(r,'Q_C2_own_source'),8500+int(step)),
              'Q_other':boot(rows,lambda r:f(r,'Q_C2_other_sources'),8600+int(step)),
              'Q_full':boot(rows,lambda r:f(r,'Q_C2_full'),8700+int(step)),
              'speed_error':boot(rows,lambda r:f(r,'speed_error_m_s'),8800+int(step)),
              'abs_own':boot(rows,lambda r:abs(f(r,'D_C2_own_source')),8900+int(step)),
              'abs_other':boot(rows,lambda r:abs(f(r,'D_C2_other_sources')),9000+int(step))}
        row={'arm':arm,'update':int(step),'split':split,'family':fam,'category':cat,'targets':len(rows),
             'own_correct_n':sum(own(r) for r in rows),'full_correct_n':sum(full(r) for r in rows),
             'harmful_n':sum(harmful(r) for r in rows),'harmful_denominator':sum(own(r) for r in rows),
             'beneficial_n':sum(beneficial(r) for r in rows),'beneficial_denominator':sum(not own(r) for r in rows)}
        for name,(m,lo,hi) in vals.items():row.update({name+'_mean':m,name+'_ci95_low':lo,name+'_ci95_high':hi})
        row['Q_own_median']=float(np.median([f(r,'Q_C2_own_source') for r in rows]))
        row['Q_other_median']=float(np.median([f(r,'Q_C2_other_sources') for r in rows]))
        row['Q_full_median']=float(np.median([f(r,'Q_C2_full') for r in rows]))
        summary.append(row)
        if arm=='mature_shared':
            for paired_arm in ('mature_reconstruction','mature_physics'):
                summary.append({**row,'arm':paired_arm,'shared_initialization':True})
    write(a.out/'interference_summary.csv',summary)

    # Compare the shared initialization with every later point. Match source, foot and family;
    # retain category-stable targets for the primary longitudinal directional contrast.
    matched=[];transitions=[]
    baseline=[r for r in source_rows if r['arm']=='mature_shared' and int(r['update'])==0]
    for arm in ('mature_reconstruction','mature_physics'):
      steps=sorted({int(r['update']) for r in source_rows if r['arm']==arm})
      for step in steps:
       for split in ('train','val'):
        left={(r['source_id'],int(r['foot']),r['family']):r for r in baseline if r['split']==split}
        right={(r['source_id'],int(r['foot']),r['family']):r for r in source_rows if r['arm']==arm and int(r['update'])==step and r['split']==split}
        pairs=[(left[k],right[k]) for k in left.keys()&right.keys()]
        for fam in ('AIR','SLIDE'):
         pp=[(x,y) for x,y in pairs if x['family']==fam]
         stable=[(x,y) for x,y in pp if x['fixed_category']==y['fixed_category'] and x['fixed_category'] in ('underpredicted','overpredicted')]
         for cat in ('underpredicted','overpredicted'):
          cr=[(x,y) for x,y in stable if x['fixed_category']==cat]
          for metric,fn in [('own_correct',lambda r:float(float(r['Q_C2_own_source'])>0)),('full_correct',lambda r:float(float(r['Q_C2_full'])>0)),('harmful',lambda r:float(float(r['Q_C2_own_source'])>0 and float(r['Q_C2_full'])<0)),('Q_own',lambda r:float(r['Q_C2_own_source'])),('Q_other',lambda r:float(r['Q_C2_other_sources'])),('Q_full',lambda r:float(r['Q_C2_full'])),('speed_error',lambda r:float(r['speed_error_m_s']))]:
           # Bootstrap paired changes at source level, preserving feet within a source.
           pseudo=[{'source_id':y['source_id'],'d':fn(y)-fn(x),'v':fn(y)} for x,y in cr]
           md=boot(pseudo,lambda r:r['d'],seed=12000+step+len(fam)+len(cat));mv=boot(pseudo,lambda r:r['v'],seed=13000+step)
           matched.append({'arm':arm,'from_update':0,'to_update':step,'split':split,'family':fam,'stable_category':cat,'targets':len(cr),'metric':metric,'baseline_paired_mean':(mv[0]-md[0]) if md[0] is not None else None,'later_paired_mean':mv[0],'change_mean':md[0],'change_ci95_low':md[1],'change_ci95_high':md[2]})
         cc=defaultdict(int)
         for x,y in pp:
          cc[f"{x['fixed_category']}->{y['fixed_category']}"]+=1
          if y['speed_error_m_s']<x['speed_error_m_s']:cc['error_lower']+=1
          elif y['speed_error_m_s']>x['speed_error_m_s']:cc['error_higher']+=1
          else:cc['error_equal']+=1
         transitions.append({'arm':arm,'from_update':0,'to_update':step,'split':split,'family':fam,'matched_targets':len(pp),**dict(cc)})
    write(a.out/'matched_longitudinal.csv',matched)
    write(a.out/'matched_transition_counts.csv',transitions)

    # Existing compatible metrics only: no generation is launched here.
    eval_rows=[];grad_rows=[]
    for arm,folder in [('reconstruction','reconstruction'),('physics','physics_c_0.0003890523122530724')]:
      root=MATURE/folder
      for p in sorted(root.glob('metrics_*.json')):
       step=int(p.stem.split('_')[1]);rows=json.loads(p.read_text())
       keys=('sticking_cm_s','sticking_interval_mean_net_cm','airborne_clearance_cm','airborne_ankle_toe_speed_m_s','root_travel_m','root_speed_m_s','root_relative_joint_speed_m_s','root_relative_joint_rom_m','penetration_cm')
       out={'arm':arm,'update':step,'source_file':str(p),'prompt_count':len(rows)}
       for k in keys:
        z=[float(x[k]) for x in rows if k in x and finite(x[k])];out[k+'_mean']=float(np.mean(z)) if z else None
       out['slide_speed']='unavailable_in_saved_metric_definition'
       eval_rows.append(out)
      for p in sorted(root.glob('quality_*.json')):
       q=json.loads(p.read_text());step=int(q['step']);out={'arm':arm,'update':step,'metric_type':'quality','source_file':str(p),**q.get('values',{})};eval_rows.append(out)
      for p in sorted(root.glob('grad_*.json')):
       step=int(p.stem.split('_')[1]);g=json.loads(p.read_text())
       for z in g:
        grad_rows.append({'arm':arm,'update':step,'source_file':str(p),'batch':z.get('batch'),'batch_sha256':z.get('batch_sha256'),'reconstruction_gradient_norm':z.get('reconstruction_gradient_norm'),'physical_gradient_norm':z.get('physical_gradient_norm'),'reconstruction_physics_cosine':z.get('cosine'),'physical_gradient_in_training':z.get('physical_gradient_in_training'),'diagnostic_c_pidm':z.get('diagnostic_c_pidm')})
    write(a.out/'existing_training_evaluation_metrics.csv',eval_rows)
    write(a.out/'existing_gradient_audits.csv',grad_rows)

    # Plots use checkpoint-native subsets and never interpolate missing checkpoints.
    try:
      import matplotlib.pyplot as plt
      fig,ax=plt.subplots(figsize=(9,5))
      for arm,color in [('mature_reconstruction','#276FBF'),('mature_physics','#D1495B')]:
       for split,style in [('train','-'),('val','--')]:
        for fam,marker in [('AIR','o'),('SLIDE','s')]:
         for cat,alpha in [('underpredicted',.65),('overpredicted',1.)]:
          rr=sorted([r for r in summary if r['arm']==arm and r['split']==split and r['family']==fam and r['category']==cat and r['harmful_given_own_correct_mean'] is not None],key=lambda r:r['update'])
          if rr:ax.scatter([r['update'] for r in rr],[r['harmful_given_own_correct_mean'] for r in rr],color=color,marker=marker,alpha=alpha,label=f'{arm.removeprefix("mature_")} {fam} {cat[:3]} {split}',s=30)
      ax.set(xlabel='Training update',ylabel='Fraction of own-correct targets reversed',title='Harmful cross-source interference');ax.set_ylim(0,1);ax.grid(alpha=.25);ax.legend(fontsize=7,ncol=3);fig.tight_layout();fig.savefig(a.out/'harmful_interference_rate.png',dpi=160);plt.close(fig)
      fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
      for ax,metric,title in [(axes[0],'beneficial_given_own_wrong_mean','Beneficial cross-source correction'),(axes[1],'full_correct_mean','Full C2 corrective direction')]:
       for arm,color in [('mature_reconstruction','#276FBF'),('mature_physics','#D1495B')]:
        for split,style in [('train','-'),('val','--')]:
         for fam,marker in [('AIR','o'),('SLIDE','s')]:
          for cat,alpha in [('underpredicted',.65),('overpredicted',1.)]:
           rr=sorted([r for r in summary if r['arm']==arm and r['split']==split and r['family']==fam and r['category']==cat and r.get(metric) is not None],key=lambda r:r['update'])
           if rr:ax.scatter([r['update'] for r in rr],[r[metric] for r in rr],color=color,marker=marker,alpha=alpha,label=f'{arm.removeprefix("mature_")} {fam} {cat[:3]} {split}',s=30)
       ax.set(xlabel='Training update',title=title);ax.set_ylim(0,1);ax.grid(alpha=.25);ax.legend(fontsize=6,ncol=2)
      axes[0].set_ylabel('Fraction');fig.tight_layout();fig.savefig(a.out/'corrective_direction_rate.png',dpi=160);plt.close(fig)
    except ImportError:pass
    print(json.dumps({'per_source_rows':len(source_rows),'summary_rows':len(summary),'matched_rows':len(matched),'transitions':len(transitions),'input_checks':len(input_checks)}))

if __name__=='__main__':main()
