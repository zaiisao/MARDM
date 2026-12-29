#!/usr/bin/env python3
"""Compact source-paired summaries for Stage 6 frozen generation traces."""
import csv,gzip,sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results'
def read(path):
    if not path.exists() and path.with_suffix(path.suffix+'.gz').exists(): path=path.with_suffix(path.suffix+'.gz')
    op=gzip.open if path.suffix=='.gz' else open
    with op(path,'rt' if path.suffix=='.gz' else 'r',newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    if rows:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def boot(v,seed):
    x=np.asarray(v,float);x=x[np.isfinite(x)]
    if not len(x):return np.nan,np.nan,np.nan
    q=np.random.default_rng(seed).choice(x,(20000,len(x)),replace=True).mean(1)
    return float(x.mean()),float(np.quantile(q,.025)),float(np.quantile(q,.975))
def bysource(rows,key,metric):
    d={}
    for r in rows:
        if r.get(metric,'') not in ('',None):d.setdefault(int(r[key]),[]).append(float(r[metric]))
    return {k:float(np.mean(v)) for k,v in d.items()}
def main():
    hyb=[];inn=[];outer=[];root=[]
    for arm in ('A','B'):
      for weight in ('raw','ema'):
        pre=OUT/f'stage6_{arm}_{weight}'
        rows=read(Path(str(pre)+'_hybrid_per_motion.csv'))
        for direction in ('stick_to_slide','slide_to_stick'):
          for metric in ('target_support_speed_m_s','target_net_displacement_m','opposite_support_speed_m_s','root_speed_m_s','root_travel_m'):
            phase={p:bysource([r for r in rows if r['direction']==direction and r['phase']==p],'panel_index',metric) for p in ('original','direct_only','indirect_only','complete')}
            common=set.intersection(*(set(v) for v in phase.values()))
            for p in ('direct_only','indirect_only','complete'):
                delta=[phase[p][i]-phase['original'][i] for i in sorted(common)];m,lo,hi=boot(delta,62000+len(hyb))
                hyb.append(dict(arm=arm,weight=weight,direction=direction,metric=metric,contrast=p+'-original',sources=len(delta),mean_delta=m,CI_low=lo,CI_high=hi,median_delta=float(np.median(delta))))
            delta=[phase['complete'][i]-phase['direct_only'][i]-phase['indirect_only'][i]+phase['original'][i] for i in sorted(common)];m,lo,hi=boot(delta,72000+len(hyb))
            hyb.append(dict(arm=arm,weight=weight,direction=direction,metric=metric,contrast='interaction',sources=len(delta),mean_delta=m,CI_low=lo,CI_high=hi,median_delta=float(np.median(delta))))
        tr=read(Path(str(pre)+'_outer_trace.csv'))
        for t in range(50):
            group=[r for r in tr if r.get('inner_t','')!='' and int(r['inner_t'])==t]
            for metric in ('inner_x_delta_norm_mean','inner_x0_delta_norm_mean','reverse_mean_delta_norm_mean','inner_x_to_x0_delta_cosine_mean','inner_x0_to_final_token_delta_cosine_mean','projected_condition_delta_norm_mean','projected_condition_norm_mean','context_time_condition_norm_mean'):
                vals=bysource(group,'panel_index',metric);m,lo,hi=boot(list(vals.values()),81000+len(inn));inn.append(dict(arm=arm,weight=weight,inner_t=t,metric=metric,sources=len(vals),mean=m,CI_low=lo,CI_high=hi))
        for t in range(18):
            group=[r for r in tr if r.get('inner_t','')=='' and int(r['round'])==t]
            for metric in ('input_context_delta_mean','mar_hidden_all_delta_mean','mar_hidden_affected_delta_mean','mar_hidden_unaffected_delta_mean','diffmlp_output_affected_delta_mean','diffmlp_output_unaffected_delta_mean','new_commit_delta_mean'):
                vals=bysource(group,'panel_index',metric);m,lo,hi=boot(list(vals.values()),91000+len(outer));outer.append(dict(arm=arm,weight=weight,round=t,metric=metric,sources=len(vals),mean=m,CI_low=lo,CI_high=hi))
        rr=read(Path(str(pre)+'_root_relative.csv'))
        for direction in ('stick_to_slide','slide_to_stick'):
          for metric in ('signed_support_projection_m_s','signed_root_projection_m_s','signed_relative_projection_m_s','support_speed_change_m_s','decomposition_max_abs_m_s'):
            vals=bysource([r for r in rr if r['direction']==direction],'panel_index',metric);m,lo,hi=boot(list(vals.values()),101000+len(root));root.append(dict(arm=arm,weight=weight,direction=direction,metric=metric,sources=len(vals),mean=m,CI_low=lo,CI_high=hi,median=np.median(list(vals.values()))))
    state=[]
    for arm in ('A','B'):
     for weight in ('raw','ema'):
      q=read(OUT/f'stage6_{arm}_{weight}_state_projection.csv')
      for foot in ('left','right'):
       for region in ('flat','forefoot','toe_tip'):
        v=[float(r['projected_delta_norm']) for r in q if r['foot']==foot and r['region']==region]
        state.append(dict(arm=arm,weight=weight,foot=foot,region=region,offsets=len(v),mean_projected_contrast_norm=np.mean(v),min_projected_contrast_norm=min(v),max_projected_contrast_norm=max(v)))
    write(OUT/'stage6_hybrid_aggregate.csv',hyb);write(OUT/'stage6_inner_aggregate.csv',inn);write(OUT/'stage6_outer_aggregate.csv',outer);write(OUT/'stage6_root_relative_aggregate.csv',root);write(OUT/'stage6_state_projection_summary.csv',state)
    # Reuse the corrected quality / contact evaluator on the archived matched world panels.
    repo=ROOT.parents[1];sys.path.insert(0,str(repo));sys.path.insert(0,str(repo/'research/mature-human-rewrite-continuation'))
    import evaluate_contact_conditioning as audit
    from models.foot_contact.geometry import foot_measurements,support_indices
    panel_path=Path('/disk2/janine/mardm_historical_optimizer_recovery_2k/controlled_localized_2000_32.npz')
    with np.load(panel_path,allow_pickle=False) as z:panel={k:z[k].copy() for k in z.files}
    import json
    episodes=json.loads(str(panel['episode_metadata'].item()));rows=[];tol=2*.020287618041038513
    edge_rows=[]
    for arm in ('A','B'):
     for weight in ('raw','ema'):
      for seed in (2026121501,2026121502):
       for i,ep in enumerate(episodes):
        if int(panel['indices'][i]) not in (67,255,121,72):continue
        side=int(ep['side']);geo=torch.as_tensor(panel['geometry'][i].reshape(2,6),dtype=torch.float32)
        states=torch.as_tensor(panel['original_states'][i:i+1],dtype=torch.long);supports=[];feet=[];roots=[]
        for cond in ('original','localized'):
         q=torch.as_tensor(panel[f'{arm}_{weight}_{seed}_{cond}'][i:i+1],dtype=torch.float32)
         ankle=q[:,:,[7,8]].transpose(1,2).reshape(2,196,3);toe=q[:,:,[10,11]].transpose(1,2).reshape(2,196,3)
         pts,_,_=foot_measurements(ankle,toe,geo);pts=pts.reshape(1,2,196,3,3)
         sup=pts.gather(3,support_indices(states)[...,None,None].expand(-1,-1,-1,1,3)).squeeze(3)[0]
         supports.append(sup.numpy());feet.append(pts.numpy()[0]);roots.append(q[0,:,0].numpy())
        for frame in range(int(ep['start_frame']),int(ep['end_frame_exclusive'])-1):
         vb=(supports[0][side,frame+1]-supports[0][side,frame])*20;va=(supports[1][side,frame+1]-supports[1][side,frame])*20
         rb=(roots[0][frame+1]-roots[0][frame])*20;ra=(roots[1][frame+1]-roots[1][frame])*20
         edge_rows.append(dict(arm=arm,weight=weight,seed=seed,panel_index=int(panel['indices'][i]),caption=str(panel['captions'][i]),direction=ep['direction'],region=ep['region'],foot=('left','right')[side],start_frame=ep['start_frame'],end_frame_exclusive=ep['end_frame_exclusive'],edge=frame,
          original_support_speed_m_s=float(np.linalg.norm(vb[[0,2]])),intervened_support_speed_m_s=float(np.linalg.norm(va[[0,2]])),support_speed_delta_m_s=float(np.linalg.norm(va[[0,2]])-np.linalg.norm(vb[[0,2]])),
          original_root_speed_m_s=float(np.linalg.norm(rb[[0,2]])),intervened_root_speed_m_s=float(np.linalg.norm(ra[[0,2]])),support_height_before_m=float((supports[0][side,frame,1]+supports[0][side,frame+1,1])/2),support_height_after_m=float((supports[1][side,frame,1]+supports[1][side,frame+1,1])/2),
          min_foot_height_before_m=float(feet[0][side,frame:frame+2,:,1].min()),min_foot_height_after_m=float(feet[1][side,frame:frame+2,:,1].min())))
    write(OUT/'stage6_selected_case_edges.csv',edge_rows)
    for arm in ('A','B'):
      for weight in ('raw','ema'):
       for seed in (2026121501,2026121502):
        for cond in ('original','localized'):
         world=panel[f'{arm}_{weight}_{seed}_{cond}'];states=panel['original_states'] if cond=='original' else panel['localized_states']
         independent=audit.independent_metrics(world,panel['geometry'],panel['lengths'],tol);plan=audit.extra_plan_metrics(world,states,panel['geometry'],panel['lengths'])
         for i,ep in enumerate(episodes):rows.append(dict(arm=arm,weight=weight,seed=seed,condition=cond,panel_index=int(panel['indices'][i]),direction=ep['direction'],**independent[i],**plan[i]))
    write(OUT/'stage6_motion_metrics_per_source.csv',rows);agg=[]
    metrics=[k for k in rows[0] if k not in ('arm','weight','seed','condition','panel_index','direction')]
    for arm in ('A','B'):
     for weight in ('raw','ema'):
      for direction in ('stick_to_slide','slide_to_stick'):
       ids=sorted({int(r['panel_index']) for r in rows if r['arm']==arm and r['weight']==weight and r['direction']==direction})
       for metric in metrics:
        delta=[];aa=[];bb=[]
        for i in ids:
         a=[float(r[metric]) for r in rows if r['arm']==arm and r['weight']==weight and r['direction']==direction and int(r['panel_index'])==i and r['condition']=='original' and r.get(metric) not in (None,'')]
         b=[float(r[metric]) for r in rows if r['arm']==arm and r['weight']==weight and r['direction']==direction and int(r['panel_index'])==i and r['condition']=='localized' and r.get(metric) not in (None,'')]
         if a and b:aa.append(np.mean(a));bb.append(np.mean(b));delta.append(np.mean(b)-np.mean(a))
        if delta:
         m,lo,hi=boot(delta,111000+len(agg));agg.append(dict(arm=arm,weight=weight,direction=direction,metric=metric,sources=len(delta),original_mean=np.mean(aa),localized_mean=np.mean(bb),mean_delta=m,CI_low=lo,CI_high=hi))
    write(OUT/'stage6_motion_metrics_aggregate.csv',agg)
    fig,ax=plt.subplots(2,2,figsize=(10,7),sharex=True);colors={'A':'#4477aa','B':'#cc6677'}
    for j,(weight,direction) in enumerate([('raw','slide_to_stick'),('raw','stick_to_slide'),('ema','slide_to_stick'),('ema','stick_to_slide')]):
     a=ax.flat[j]
     for arm in ('A','B'):
      for phase,mark in [('direct_only-original','o'),('indirect_only-original','^'),('complete-original','s')]:
       x=next((r for r in hyb if r['weight']==weight and r['direction']==direction and r['arm']==arm and r['metric']=='root_speed_m_s' and r['contrast']==phase),None)
       y=next((r for r in hyb if r['weight']==weight and r['direction']==direction and r['arm']==arm and r['metric']=='target_support_speed_m_s' and r['contrast']==phase),None)
       if x and y:a.scatter(x['mean_delta'],y['mean_delta'],color=colors[arm],marker=mark,label=f'{arm} {phase.split("-")[0]}')
     a.axhline(0,color='.7',lw=.7);a.axvline(0,color='.7',lw=.7);a.set(title=f'{weight.upper()} {direction.replace("_"," → ")}',xlabel='Δ root speed (m/s)',ylabel='Δ target support speed (m/s)')
    h,l=ax.flat[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=3,fontsize=8);fig.tight_layout(rect=(0,.08,1,1));fig.savefig(OUT/'stage6_hybrid_localization.png',dpi=160);plt.close(fig)
    print('wrote source-paired bootstrap summaries, motion metrics and hybrid plot')
if __name__=='__main__':main()
