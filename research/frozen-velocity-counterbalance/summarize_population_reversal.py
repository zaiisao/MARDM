"""Summarize frozen source-level C2 direction attribution and saved mixed outcomes."""
import argparse,csv,json,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
csv.field_size_limit(100_000_000)

def read(p):
    with open(p,newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    if not rows:return
    with open(p,'w',newline='') as f:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
def boot_ci(vals,seed=93612,n=4000):
    x=np.asarray([float(v) for v in vals if v is not None and math.isfinite(float(v))],float)
    if not len(x):return (None,None,None)
    rng=np.random.default_rng(seed);z=x[rng.integers(0,len(x),(n,len(x)))].mean(1)
    return float(x.mean()),float(np.quantile(z,.025)),float(np.quantile(z,.975))
def source_boot_ci(rows, value, seed=93612, n=4000):
    groups=defaultdict(list)
    for r in rows:
        try: v=float(value(r))
        except (TypeError,ValueError): continue
        if math.isfinite(v): groups[str(r['source_id'])].append(v)
    if not groups:return (None,None,None)
    x=np.asarray([np.mean(v) for v in groups.values()],float)
    rng=np.random.default_rng(seed);z=x[rng.integers(0,len(x),(n,len(x)))].mean(1)
    return float(x.mean()),float(np.quantile(z,.025)),float(np.quantile(z,.975))
def asbool(x):return str(x).lower() in ('true','1')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--server',type=Path,default=Path('/disk2/janine/mardm_frozen_velocity_counterbalance/stronger_c2/final_mixed'));ap.add_argument('--population-server',type=Path,default=Path('/disk2/janine/mardm_frozen_velocity_counterbalance/population_reversal_trace/milestone2_optimized'));ap.add_argument('--out',type=Path,default=ROOT/'results/population_reversal_trace');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    attrib=[]
    for p in sorted((a.out/'attribution').glob('population_attribution_*.csv')):attrib+=read(p)
    coverage=[];blockcounts=Counter();sourceids={}
    for rep in range(4):
        meta=json.loads((a.population_server/f'sources_{rep}.json').read_text());sourceids[rep]=meta['source_indices'];split=meta['split']
        for q in read(a.server/f'adamw_motion_{rep}.csv'):
            if q['condition']!='mixed' or q['candidate']!='B' or float(q['sd_ratio'])!=1.:continue
            blocks=json.loads(q['source_movement_rows'])
            # One B row contains each source, foot, exact state, replica and non-overlap block.
            counts=Counter()
            covered=set()
            for z in blocks:
                st=int(z['state']);fam='AIR' if st==0 else ('SLIDE' if st in (2,4,6) else 'STICK')
                if fam not in ('AIR','SLIDE'):continue
                counts[(fam,int(z['foot']))]+=1;counts[(fam,int(z['foot']),'singleton')]+=int(z['edges'])==1;counts[(fam,int(z['foot']),'multiedge')]+=int(z['edges'])>1;counts[(fam,int(z['foot']),'edges')]+=int(z['edges'])
                counts[(fam,'all')]+=1;counts[(fam,'all','singleton')]+=int(z['edges'])==1;counts[(fam,'all','multiedge')]+=int(z['edges'])>1;counts[(fam,'all','edges')]+=int(z['edges'])
                counts[(fam,'all','sources')].add(int(z['source_batch_item'])) if isinstance(counts[(fam,'all','sources')],set) else None
                blockcounts[(split,rep,fam)]+=1
                covered.add((int(z['source_batch_item']),fam))
            for fam in ('AIR','SLIDE'):
                rr=[r for r in blocks if ('AIR' if int(r['state'])==0 else 'SLIDE' if int(r['state']) in (2,4,6) else '')==fam]
                for foot in ('all',0,1):
                    ss=rr if foot=='all' else [x for x in rr if int(x['foot'])==foot]
                    srcs=len({int(x['source_batch_item']) for x in ss})
                    coverage.append({'split':split,'replicate':rep,'sources_in_batch':64,'family':fam,'foot':foot,'sources_with_blocks':srcs,'blocks':len(ss),'singleton_blocks':sum(int(x['edges'])==1 for x in ss),'multi_edge_blocks':sum(int(x['edges'])>1 for x in ss),'velocity_edges':sum(int(x['edges']) for x in ss)})
            break
    write(a.out/'coverage_by_batch.csv',coverage)
    # Directional summaries: source is the unit; categories were fixed from pre-update source/family mean speed.
    summaries=[]
    keys=sorted({(r['split'],r['replicate'],r['family'],r['foot'],r['fixed_category']) for r in attrib})
    for key in keys:
        split,rep,fam,foot,cat=key;rr=[r for r in attrib if (r['split'],r['replicate'],r['family'],r['foot'],r['fixed_category'])==key]
        def frac(fn):return sum(fn(r) for r in rr)/len(rr) if rr else None
        boot_fracs={name:source_boot_ci(rr,lambda r,fn=fn:1. if fn(r) else 0.,seed=8100+int(rep)) for name,fn in (
            ('own_C2_correct_fraction',lambda r:float(r['Q_C2_own_source'])>0),
            ('full_C2_correct_fraction',lambda r:float(r['Q_C2_full'])>0),
            ('own_correct_to_full_wrong_fraction',lambda r:float(r['Q_C2_own_source'])>0 and float(r['Q_C2_full'])<0))}
        vals={}
        for field in ('Q_C2_own_source','Q_C2_other_sources','Q_C2_full','Q_B','Q_B_plus_C2_1x','Q_B_plus_C2_4x','Q_B_plus_C2_16x','Q_B_plus_C2_64x'):
            vals[field]=boot_ci([float(r[field]) for r in rr],seed=93612+int(rep))
        summaries.append({'split':split,'replicate':rep,'family':fam,'foot':foot,'preupdate_category':cat,'n_sources':len(rr),'own_C2_correct_fraction':frac(lambda r:float(r['Q_C2_own_source'])>0),'own_C2_correct_fraction_ci_low':boot_fracs['own_C2_correct_fraction'][1],'own_C2_correct_fraction_ci_high':boot_fracs['own_C2_correct_fraction'][2],'full_C2_correct_fraction':frac(lambda r:float(r['Q_C2_full'])>0),'full_C2_correct_fraction_ci_low':boot_fracs['full_C2_correct_fraction'][1],'full_C2_correct_fraction_ci_high':boot_fracs['full_C2_correct_fraction'][2],'own_correct_to_full_wrong_fraction':frac(lambda r:float(r['Q_C2_own_source'])>0 and float(r['Q_C2_full'])<0),'own_correct_to_full_wrong_fraction_ci_low':boot_fracs['own_correct_to_full_wrong_fraction'][1],'own_correct_to_full_wrong_fraction_ci_high':boot_fracs['own_correct_to_full_wrong_fraction'][2],'own_wrong_to_full_correct_fraction':frac(lambda r:float(r['Q_C2_own_source'])<0 and float(r['Q_C2_full'])>0),'D_full_zero_fraction':frac(lambda r:float(r['Q_C2_full'])==0),**{field+'_mean':v[0] for field,v in vals.items()},**{field+'_ci_low':v[1] for field,v in vals.items()},**{field+'_ci_high':v[2] for field,v in vals.items()}})
    # Pooled three training batches and separate validation, still resampling source rows.
    for split in ('train','val'):
        for fam in ('AIR','SLIDE'):
            for foot in (0,1):
             for cat in ('underpredicted','overpredicted','near_stationary'):
                rr=[r for r in attrib if r['split']==split and r['family']==fam and int(r['foot'])==foot and r['fixed_category']==cat]
                if not rr:continue
                row={'split':split,'replicate':'pooled','family':fam,'foot':foot,'preupdate_category':cat,'n_sources':len(rr),'own_C2_correct_fraction':sum(float(r['Q_C2_own_source'])>0 for r in rr)/len(rr),'full_C2_correct_fraction':sum(float(r['Q_C2_full'])>0 for r in rr)/len(rr),'own_correct_to_full_wrong_fraction':sum(float(r['Q_C2_own_source'])>0 and float(r['Q_C2_full'])<0 for r in rr)/len(rr),'own_wrong_to_full_correct_fraction':sum(float(r['Q_C2_own_source'])<0 and float(r['Q_C2_full'])>0 for r in rr)/len(rr),'D_full_zero_fraction':sum(float(r['Q_C2_full'])==0 for r in rr)/len(rr)}
                for key,fn in (('own_C2_correct_fraction',lambda r:float(r['Q_C2_own_source'])>0),('full_C2_correct_fraction',lambda r:float(r['Q_C2_full'])>0),('own_correct_to_full_wrong_fraction',lambda r:float(r['Q_C2_own_source'])>0 and float(r['Q_C2_full'])<0)):
                    _,lo,hi=source_boot_ci(rr,lambda r,fn=fn:1. if fn(r) else 0.,seed=8100+len(rr));row[key+'_ci_low']=lo;row[key+'_ci_high']=hi
                for field in ('Q_C2_own_source','Q_C2_other_sources','Q_C2_full','Q_B','Q_B_plus_C2_1x','Q_B_plus_C2_4x','Q_B_plus_C2_16x','Q_B_plus_C2_64x'):
                    m,lo,hi=source_boot_ci(rr,lambda r:float(r[field]),seed=93612+len(rr));row[field+'_mean']=m;row[field+'_ci_low']=lo;row[field+'_ci_high']=hi
                summaries.append(row)
    write(a.out/'causal_summary.csv',summaries)
    # Contributor-state projections use the same target sign Q = sign(ref-pred) * D.
    contributor=[]
    for split in ('train','val'):
        for fam in ('AIR','SLIDE'):
            colnames=sorted({k for r in attrib if r['split']==split for k in r if k.startswith('D_group_')})
            for foot in (0,1):
             for cat in ('underpredicted','overpredicted','near_stationary'):
                target=[r for r in attrib if r['split']==split and r['family']==fam and int(r['foot'])==foot and r['fixed_category']==cat]
                if not target:continue
                for col in colnames:
                    vals=[float(r['correct_direction_sign'])*float(r[col]) for r in target if r.get(col,'')!='']
                    if not vals:continue
                    m,lo,hi=source_boot_ci(target,lambda r:float(r['correct_direction_sign'])*float(r[col]),seed=5000+len(vals))
                    contributor.append({'split':split,'target_family':fam,'target_foot':foot,'target_preupdate_category':cat,'contributor_group':col.removeprefix('D_group_'),'n_target_sources':len(vals),'mean_Q_contribution':m,'ci_low':lo,'ci_high':hi,'interpretation':'positive moves target source-foot-family mean speed toward reference'})
    write(a.out/'contributor_summary.csv',contributor)
    # Offline reduction directions from the six already-computed contributor gradients.
    reductions=[]
    for split in ('train','val'):
        rr=[r for r in attrib if r['split']==split]
        block_rows=[]
        for rep in range(4):
            meta=json.loads((a.population_server/f'sources_{rep}.json').read_text())
            if meta['split']!=split:continue
            # Counts from one native B row; source movement block records use exact original masks and boundaries.
            for q in read(a.server/f'adamw_motion_{rep}.csv'):
                if q['condition']!='mixed' or q['candidate']!='B' or float(q['sd_ratio'])!=1.:continue
                for z in json.loads(q['source_movement_rows']):
                    st=int(z['state']);fam='AIR' if st==0 else ('SLIDE' if st in (2,4,6) else 'STICK')
                    if fam in ('AIR','SLIDE'):
                        ref=float(z['reference_speed_m_s']);pred=float(z['pred_speed_m_s'])
                        cat=z['category_fixed_from_preupdate']
                        block_rows.append((fam,cat))
                break
        count=Counter(block_rows);total=sum(count.values());family_n={f:sum(count[(f,c)] for c in ('underpredicted','overpredicted','near_stationary')) for f in ('AIR','SLIDE')}
        # weights preserve native sum-of-block coefficient mass, i.e. positive common normalization.
        w3={f:total/(2*family_n[f]) for f in ('AIR','SLIDE') if family_n[f]}
        r2={}
        for fam in ('AIR','SLIDE'):
            nslow=count[(fam,'underpredicted')];nfast=count[(fam,'overpredicted')];nf=family_n[fam]
            r2[(fam,'underpredicted')]=nf/(2*nslow) if nslow else 0.
            r2[(fam,'overpredicted')]=nf/(2*nfast) if nfast else 0.
            r2[(fam,'near_stationary')]=1.
        sumw=sum(count[(f,c)]*r2[(f,c)] for f in ('AIR','SLIDE') for c in ('underpredicted','overpredicted','near_stationary'))
        common=total/sumw if sumw else 1.
        r2={k:v*common for k,v in r2.items()}
        for red in ('R0_native','R2_equal_direction_within_family','R3_equal_AIR_SLIDE','R4_same_source_only'):
            for fam in ('AIR','SLIDE'):
                for cat in ('underpredicted','overpredicted','near_stationary'):
                    tr=[r for r in rr if r['family']==fam and r['fixed_category']==cat]
                    if not tr:continue
                    qs=[]
                    for r in tr:
                        if red=='R0_native':q=float(r['Q_C2_full'])
                        elif red=='R4_same_source_only':q=float(r['Q_C2_own_source'])
                        else:
                            sgn=float(r['correct_direction_sign']);q=0.
                            for group in ('AIR','SLIDE'):
                                for cc in ('underpredicted','overpredicted','near_stationary'):
                                    col=f'D_group_{group}_{cc}'
                                    val=float(r.get(col,0) or 0)
                                    weight=(r2[(group,cc)] if red=='R2_equal_direction_within_family' else w3[group])
                                    q+=sgn*val*weight
                        qs.append(q)
                    _,lo,hi=source_boot_ci(tr,lambda r:(float(r['Q_C2_full']) if red=='R0_native' else float(r['Q_C2_own_source']) if red=='R4_same_source_only' else sum(float(r['correct_direction_sign'])*float(r.get(f'D_group_{g}_{cc}',0) or 0)*(r2[(g,cc)] if red=='R2_equal_direction_within_family' else w3[g]) for g in ('AIR','SLIDE') for cc in ('underpredicted','overpredicted','near_stationary'))),seed=222+len(tr))
                    reductions.append({'split':split,'reduction':red,'target_family':fam,'target_category':cat,'n_sources':len(tr),'correct_direction_fraction':sum(x>0 for x in qs)/len(qs),'mean_Q':float(np.mean(qs)),'median_Q':float(np.median(qs)),'source_boot_ci_low':lo,'source_boot_ci_high':hi,'native_block_count':total,'r2_common_scale':common,'r3_air_weight':w3.get('AIR'),'r3_slide_weight':w3.get('SLIDE')})
    write(a.out/'reduction_summary.csv',reductions)
    # Saved finite AdamW outcomes are joined separately from raw-gradient attribution.
    outcomes=[]
    paired=read(ROOT/'results/stronger_c2/final/source_movement_paired_vs_B.csv')
    for split in ('train','val'):
        for fam in ('AIR','SLIDE'):
            for cat in ('underpredicted','overpredicted','near_stationary'):
                for precision,ratio in ((1,1.),(4,.5),(16,.25),(64,.125)):
                    qq=[q for q in paired if q['split']==split and q['condition']=='mixed' and q['family']==fam and q['category']==cat and q['candidate']=='C2' and float(q['sd_ratio'])==ratio]
                    if not qq:continue
                    sp=[float(q['pred_speed_m_s_change_vs_B']) for q in qq]
                    err=[float(q['speed_error_reduction_vs_checkpoint_change_vs_B']) for q in qq]
                    m,lo,hi=source_boot_ci(qq,lambda q:float(q['speed_error_reduction_vs_checkpoint_change_vs_B']),seed=600+precision+len(qq))
                    outcomes.append({'split':split,'state_family':fam,'preupdate_category':cat,'precision':precision,'n_source_records':len(qq),'n_unique_source_ids':len({q['source_id'] for q in qq}),'mean_speed_change_C2_minus_B_m_s':float(np.mean(sp)),'fraction_speed_change_positive':sum(x>0 for x in sp)/len(sp),'mean_speed_error_improvement_vs_B_m_s':m,'error_improvement_ci_low':lo,'error_improvement_ci_high':hi,'fraction_source_error_improved_vs_B':sum(x>0 for x in err)/len(err),'fraction_source_error_worsened_vs_B':sum(x<0 for x in err)/len(err)})
    write(a.out/'finite_optimizer_outcomes.csv',outcomes)
    print(f'Attribution rows: {len(attrib)}; saved summaries in {a.out}')
if __name__=='__main__':main()
