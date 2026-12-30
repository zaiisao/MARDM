"""Compact summaries for the stronger-C2 frozen replay; no training state is touched."""
import argparse,csv,gzip,json,math,statistics
from collections import defaultdict
from pathlib import Path
import numpy as np
csv.field_size_limit(2**31-1)

def read(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    if not rows:return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def tci(xs):
    xs=np.asarray([float(x) for x in xs if x not in ('',None) and math.isfinite(float(x))])
    if len(xs)==0:return (None,None,None)
    m=float(xs.mean());fac={2:12.706,3:4.303,4:3.182,5:2.776}.get(len(xs),1.96)
    h=fac*float(xs.std(ddof=1))/math.sqrt(len(xs)) if len(xs)>1 else float('nan')
    return (m,m-h,m+h)
def boot(xs,seed=9321,n=3000):
    x=np.asarray([v for v in xs if v is not None and math.isfinite(float(v))],float)
    if not len(x):return (None,None,None)
    rng=np.random.default_rng(seed); ix=rng.integers(0,len(x),(n,len(x))); z=x[ix].mean(1)
    return float(x.mean()),float(np.quantile(z,.025)),float(np.quantile(z,.975))
def asjson(s):return json.loads(s) if s else {}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('/disk2/janine/mardm_frozen_velocity_counterbalance/stronger_c2'));ap.add_argument('--out',type=Path,default=Path('research/frozen-velocity-counterbalance/results/stronger_c2'));ap.add_argument('--only',choices=('all','mixed','fixed'),default='all');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    recs=[]; grads=[]; source_rows=[]; metas={}
    for sub in (('mixed','fixed') if a.only=='all' else (a.only,)):
        d=a.root/f'final_{sub}' if (a.root/f'final_{sub}').exists() else a.root/sub
        for rep in range(4):
            sp=d/f'sources_{rep}.json'
            if not sp.exists():continue
            meta=json.loads(sp.read_text());metas[(sub,rep)]=meta
            comp=json.loads((d/f'complete_{rep}.json').read_text())
            if not comp['model_digest_unchanged'] or not comp['optimizer_state_unchanged']:raise RuntimeError(f'restore check failed {sub}/{rep}')
            for row in read(d/f'adamw_motion_{rep}.csv'):
                row['_split']=meta['split'];row['_replicate']=rep;row['_sub']=sub;row['_source_indices']=meta['source_indices'];recs.append(row)
            for row in read(d/f'gradients_{rep}.csv'):
                row['_split']=meta['split'];row['_replicate']=rep;row['_sub']=sub;grads.append(row)
    # One optimizer row per condition/candidate/batch; compact detailed and batch-CI tables.
    optfields=['split','condition','replicate','candidate','sd_ratio','precision_multiplier','gradient_norm_preclip','gradient_clip_scale','gradient_norm_postclip','adamw_displacement_norm','relative_displacement_change_vs_B','relative_update_vector_difference_vs_B','cosine_displacement_vs_B','reconstruction_loss_first_order_change','STICK_loss_first_order_change','AIR_preservation_first_order_change','SLIDE_preservation_first_order_change','actual_reconstruction_change','actual_STICK_loss_change','actual_B_objective_change','actual_C2_AIR_change','actual_C2_SLIDE_change','actual_combined_objective_change','scaled_gradient_max_abs_identity_error','finite_forward']
    opt=[]
    for r in recs:
        if r['_sub']=='mixed' and r['_replicate']==0: pass
        d={k:r.get(k,'') for k in optfields};d['split']=r['_split'];d['replicate']=r['_replicate'];opt.append(d)
    write(a.out/'optimizer_by_batch.csv',opt)
    groups=defaultdict(list)
    for r in opt:
        key=(r['split'],r['condition'],r['candidate'],r['sd_ratio']);groups[key].append(r)
    summary=[]
    metrics=['gradient_norm_preclip','gradient_clip_scale','gradient_norm_postclip','adamw_displacement_norm','relative_displacement_change_vs_B','relative_update_vector_difference_vs_B','cosine_displacement_vs_B','reconstruction_loss_first_order_change','STICK_loss_first_order_change','AIR_preservation_first_order_change','SLIDE_preservation_first_order_change','actual_reconstruction_change','actual_STICK_loss_change','actual_B_objective_change','actual_C2_AIR_change','actual_C2_SLIDE_change','actual_combined_objective_change']
    for key,rr in groups.items():
        base=dict(zip(('split','condition','candidate','sd_ratio'),key));base.update(n_batches=len(rr),precision_multiplier=(0 if base['candidate']=='B' else 1/float(base['sd_ratio'])**2))
        for m in metrics:
            mm,lo,hi=tci([x.get(m) for x in rr]);base[m]=mm;base[m+'_ci_low']=lo;base[m+'_ci_high']=hi
        summary.append(base)
    write(a.out/'optimizer_summary.csv',summary)
    # Motion metrics in long form, plus within-batch paired candidate-minus-B changes.
    motion=[]
    for r in recs:
        before=asjson(r.get('motion_metrics_before'));after=asjson(r.get('motion_metrics_after'));delta=asjson(r.get('motion_metrics_delta'))
        for k,v in after.items():
            motion.append({'split':r['_split'],'condition':r['condition'],'replicate':r['_replicate'],'candidate':r['candidate'],'sd_ratio':r['sd_ratio'],'metric':k,'absolute_after':v,'change_from_checkpoint':delta.get(k)})
    lookup={(x['split'],x['condition'],x['replicate'],x['candidate'],x['sd_ratio'],x['metric']):x for x in motion}
    paired=[]
    for x in motion:
        if x['candidate']!='C2':continue
        b=lookup.get((x['split'],x['condition'],x['replicate'],'B','1.0',x['metric']))
        if b:paired.append({**x,'change_vs_B':float(x['absolute_after'])-float(b['absolute_after']) if x['absolute_after'] is not None and b['absolute_after'] is not None else None})
    write(a.out/'motion_by_batch.csv',motion);write(a.out/'motion_paired_vs_B.csv',paired)
    ps=defaultdict(list)
    for x in paired:ps[(x['split'],x['condition'],x['candidate'],x['sd_ratio'],x['metric'])].append(x)
    psrows=[]
    for key,rr in ps.items():
        m,lo,hi=tci([x['change_vs_B'] for x in rr]);psrows.append(dict(zip(('split','condition','candidate','sd_ratio','metric'),key),n_batches=len(rr),change_vs_B=m,ci_low=lo,ci_high=hi))
    write(a.out/'motion_summary_vs_B.csv',psrows)
    # Preserve concise per-source/per-foot/per-state block rows; gzip keeps them reviewable.
    detail=[]
    for r in recs:
        raw=asjson(r.get('source_movement_rows'))
        ids=r['_source_indices']
        for q in raw:
            si=int(q['source_batch_item']);q=dict(q);q.update(split=r['_split'],condition=r['condition'],replicate=r['_replicate'],source_id=ids[si],candidate=r['candidate'],sd_ratio=r['sd_ratio'])
            detail.append(q)
    if detail:
        with gzip.open(a.out/'source_movement_blocks.csv.gz','wt',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(detail[0]));w.writeheader();w.writerows(detail)
    # Within-source aggregation avoids treating feet, blocks, or repeated diffusion replicas as independent.
    sgroups=defaultdict(list)
    for q in detail:
        cat=q['category_fixed_from_preupdate'];key=(q['split'],q['condition'],q['replicate'],q['source_id'],q['family'],cat,q['candidate'],q['sd_ratio']);sgroups[key].append(q)
    source=[]
    vals=['absolute_speed_error_m_s','baseline_speed_error_m_s','net_displacement_error_m','baseline_net_displacement_error_m','pred_speed_m_s','reference_speed_m_s','coherent_amplitude_m_s','reference_coherent_amplitude_m_s','variation_amplitude_m_s','reference_variation_amplitude_m_s','path_length_m','reference_path_length_m','block_acceleration_m_s2','vertical_speed_m_s','selected_support_height_m','grounded_fraction_at_existing_tolerance','grounded_speed_m_s']
    for key,rr in sgroups.items():
        row=dict(zip(('split','condition','replicate','source_id','family','category','candidate','sd_ratio'),key));row['n_blocks']=len(rr)
        for v in vals:
            x=[float(z[v]) for z in rr if z.get(v) is not None];row[v]=float(np.mean(x)) if x else None
        row['moves_toward_reference_fraction']=float(np.mean([z['moves_toward_reference']=='True' or z['moves_toward_reference'] is True for z in rr]))
        row['overshoot_fraction']=float(np.mean([z['overshoots_from_underpredicted']=='True' or z['overshoots_from_underpredicted'] is True for z in rr]))
        row['corrects_overprediction_fraction']=float(np.mean([z['corrects_overprediction']=='True' or z['corrects_overprediction'] is True for z in rr]))
        row['unnecessary_movement_m_s']=row['pred_speed_m_s'] if row['category']=='near_stationary' else None
        row['speed_error_reduction_vs_checkpoint']=row['baseline_speed_error_m_s']-row['absolute_speed_error_m_s'] if row['absolute_speed_error_m_s'] is not None else None
        row['net_displacement_error_reduction_vs_checkpoint']=row['baseline_net_displacement_error_m']-row['net_displacement_error_m'] if row['net_displacement_error_m'] is not None else None
        source.append(row)
    write(a.out/'source_movement_by_source.csv',source)
    source_lookup={(q['split'],q['condition'],q['replicate'],q['source_id'],q['family'],q['category'],q['candidate'],q['sd_ratio']):q for q in source}
    paired_source=[]
    for q in source:
        if q['candidate']!='C2':continue
        key=(q['split'],q['condition'],q['replicate'],q['source_id'],q['family'],q['category'],'B','1.0')
        b=source_lookup.get(key)
        if not b:continue
        z={k:q[k] for k in ('split','condition','replicate','source_id','family','category','sd_ratio')};z['candidate']='C2'
        for v in ('speed_error_reduction_vs_checkpoint','net_displacement_error_reduction_vs_checkpoint','pred_speed_m_s','coherent_amplitude_m_s','variation_amplitude_m_s','path_length_m','block_acceleration_m_s2','grounded_speed_m_s','grounded_fraction_at_existing_tolerance'):
            av,bv=q.get(v),b.get(v);z[v+'_change_vs_B']=(float(av)-float(bv)) if av is not None and bv is not None else None
        paired_source.append(z)
    write(a.out/'source_movement_paired_vs_B.csv',paired_source)
    psg=defaultdict(list)
    for q in paired_source:
        key=(q['split'],q['condition'],q['family'],q['category'],q['sd_ratio']);psg[key].append(q)
    pss=[]
    pmetrics=('speed_error_reduction_vs_checkpoint','net_displacement_error_reduction_vs_checkpoint','pred_speed_m_s','coherent_amplitude_m_s','variation_amplitude_m_s','path_length_m','block_acceleration_m_s2','grounded_speed_m_s','grounded_fraction_at_existing_tolerance')
    for key,rr in psg.items():
        row=dict(zip(('split','condition','family','category','sd_ratio'),key));row['n_sources']=len(rr)
        for name in pmetrics:
            m,lo,hi=boot([q.get(name+'_change_vs_B') for q in rr]);row[name+'_change_vs_B']=m;row[name+'_change_vs_B_ci_low']=lo;row[name+'_change_vs_B_ci_high']=hi
        pss.append(row)
    write(a.out/'source_movement_paired_summary.csv',pss)
    ssum=defaultdict(list)
    for q in source:
        key=(q['split'],q['condition'],q['family'],q['category'],q['candidate'],q['sd_ratio']);ssum[key].append(q)
    ss=[]
    for key,rr in ssum.items():
        row=dict(zip(('split','condition','family','category','candidate','sd_ratio'),key));row['n_sources']=len(rr)
        for v in ('speed_error_reduction_vs_checkpoint','net_displacement_error_reduction_vs_checkpoint','moves_toward_reference_fraction','overshoot_fraction','corrects_overprediction_fraction','unnecessary_movement_m_s','coherent_amplitude_m_s','variation_amplitude_m_s','path_length_m','block_acceleration_m_s2','grounded_speed_m_s','grounded_fraction_at_existing_tolerance'):
            m,lo,hi=boot([q.get(v) for q in rr]);row[v]=m;row[v+'_ci_low']=lo;row[v+'_ci_high']=hi
        ss.append(row)
    write(a.out/'source_movement_summary.csv',ss)
    # Gradient components and parameter groups remain at batch resolution.
    write(a.out/'gradients_by_batch.csv',[{k:v for k,v in g.items() if not k.startswith('_')} for g in grads])
    gp=[]
    for g in grads:
        pg=asjson(g.get('parameter_groups'))
        for name,z in pg.items():gp.append({'split':g['_split'],'condition':g['condition'],'replicate':g['_replicate'],'objective':g['objective'],'parameter_group':name,**z})
    write(a.out/'gradient_parameter_groups_by_batch.csv',gp)
    summary_manifest={'source_server':str(a.root),'checkpoint_sha256':'0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1','n_train_batches':3,'n_validation_batches':1,'saved_model_and_optimizer_restoration_checked':True,'precision_multipliers':[1,4,16,64],'conditions':['mixed','t00','t01','t12','t24','t40','t49'],'source_movement_block_rows':len(detail),'source_level_rows':len(source),'training_source_ids_disjoint':True,'note':'CIs on optimizer/motion summaries use batch-level t intervals (n=3 train); movement summaries bootstrap source-level rows and do not imply independent optimizer replicates.'}
    (a.out/'summary_manifest.json').write_text(json.dumps(summary_manifest,indent=2)+'\n')
if __name__=='__main__':main()
