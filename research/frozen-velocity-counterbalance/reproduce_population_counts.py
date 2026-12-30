"""Reproduce the published mixed-timestep over-speed outcome counts from saved summaries."""
import argparse, csv
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def rows(path):
    csv.field_size_limit(100_000_000)
    with open(path,newline='') as f:return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT/'results/population_reversal_trace/eligibility_and_outcomes.csv');a=ap.parse_args()
    directional=rows(ROOT/'results/directional_source_rows.csv')
    movements=rows(ROOT/'results/stronger_c2/final/source_movement_paired_vs_B.csv')
    source_summary=rows(ROOT/'results/stronger_c2/final/source_movement_by_source.csv')
    nblocks={(q['split'],q['source_id'],q['family'],q['category'],float(q['sd_ratio'])):int(q['n_blocks']) for q in source_summary if q['condition']=='mixed' and q['candidate']=='C2'}
    # Keep one source/state only if every over-speed C2 block is locally decelerative,
    # nondegenerate, and its block count matches the matched movement record.
    dirs=defaultdict(list)
    for q in directional:
        if q['condition']=='mixed' and float(q['rho'])==.25 and q['state'] in ('0','2','4','6'):
            dirs[(q['split'],q['source_id'],q['state'])].append(q)
    sources=defaultdict(list)
    for q in movements:
        if q['condition']=='mixed' and q['candidate']=='C2' and q['family'] in ('AIR','SLIDE'):
            sources[(q['split'],q['source_id'],q['family'],float(q['sd_ratio']))].append(q)
    eligible={}
    for (split,sid,family,ratio),qs in sources.items():
        state_set={'0'} if family=='AIR' else {'2','4','6'}
        fast_total=sum(nblocks.get((split,sid,family,'overpredicted',ratio),0) for q in qs if q['category']=='overpredicted')
        if fast_total==0:continue
        rr=[r for (sp,src,st),vv in dirs.items() if sp==split and src==sid and st in state_set for r in vv]
        fast_dir=sum(round(float(r['blocks'])*(1-float(r['slow_fraction']))) for r in rr)
        all_local=all(float(r['C2_decel_when_fast'])==1 for r in rr if float(r['blocks'])*(1-float(r['slow_fraction']))>0)
        # Degenerate counts are reported over all blocks in a state, not just the selected fast subset.
        # Fast over-predicted speed blocks themselves cannot be zero-speed degeneracies.
        if fast_dir!=fast_total or not all_local:continue
        eligible[(split,sid,family,ratio)]=qs
    out=[]
    for split in ('train','val'):
        for family in ('AIR','SLIDE'):
            for ratio in (1.,.5,.25,.125):
                subset=[(k,qs) for k,qs in eligible.items() if k[0]==split and k[2]==family and k[3]==ratio]
                n=sum(any(q['category']=='overpredicted' for q in qs) for _,qs in subset)
                # One paired aggregate row per eligible source/family/candidate.
                fast=[q for _,qs in subset for q in qs if q['category']=='overpredicted']
                worsened=sum(float(q['pred_speed_m_s_change_vs_B'])>0 for q in fast)
                improved=sum(float(q['speed_error_reduction_vs_checkpoint_change_vs_B'])>0 for q in fast)
                disp_improved=sum(float(q['net_displacement_error_reduction_vs_checkpoint_change_vs_B'])>0 for q in fast)
                out.append({'split':split,'state_family':family,'precision':int(1/ratio**2),'eligible_sources':n,'already_fast_sources_accelerated_vs_B':worsened,'fraction_accelerated_vs_B':worsened/n if n else '', 'mean_speed_change_C2_minus_B_m_s':sum(float(q['pred_speed_m_s_change_vs_B']) for q in fast)/len(fast) if fast else '', 'eligible_fast_speed_error_improved_vs_B':improved,'fraction_speed_error_improved_vs_B':improved/n if n else '', 'mean_speed_error_improvement_vs_B_m_s':sum(float(q['speed_error_reduction_vs_checkpoint_change_vs_B']) for q in fast)/len(fast) if fast else '', 'eligible_fast_net_displacement_error_improved_vs_B':disp_improved,'fraction_net_displacement_error_improved_vs_B':disp_improved/n if n else '', 'mean_net_displacement_error_improvement_vs_B_m':sum(float(q['net_displacement_error_reduction_vs_checkpoint_change_vs_B']) for q in fast)/len(fast) if fast else ''})
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with open(a.out,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
    for q in out:print(q)
if __name__=='__main__':main()
