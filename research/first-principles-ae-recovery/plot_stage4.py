#!/usr/bin/env python3
"""Make compact Stage 4 trade-off, gradient, and locality figures."""
import csv,pathlib,gzip
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R=pathlib.Path('research/first-principles-ae-recovery/results')
def load(p):
 with open(R/p,newline='') as f:return list(csv.DictReader(f))
def get(rows,**kw):return next((x for x in rows if all(x[k]==str(v) for k,v in kw.items())),None)
paired=load('stage4_paired_differences.csv');grad={p:load(p+'_gradient_attribution.csv') for p in ('archived','diagnostic')}

# Paired physics-minus-proximal changes in target STICK RMS and whole-body velocity error.
fig,axs=plt.subplots(2,2,figsize=(10,8),sharex=True,sharey=True)
colors={'prox_full_physics':'#2878b5','prox_velocity_only':'#d95f02','prox_velocity_local_tokens':'#e07a1f','latent_proximity_full_physics':'#61a657','oracle_clean_proximity_full_physics':'#8a5fbf'}
for ax,kind in zip(axs.flat,('foot_drift','root_drift','foot_jitter','root_jitter')):
 for panel,mark in [('archived','o'),('diagnostic','s')]:
  for method,c in colors.items():
   x=get(paired,panel=panel,kind=kind,method=method,metric='clean_target_stick_support_speed_rms_m_s');y=get(paired,panel=panel,kind=kind,method=method,metric='clean_world_vel_rmse_h_all')
   if x and y and x['paired_difference']!='nan':
    ax.errorbar(float(x['paired_difference']),float(y['paired_difference']),xerr=[[float(x['paired_difference'])-float(x['CI_low'])],[float(x['CI_high'])-float(x['paired_difference'])]],yerr=[[float(y['paired_difference'])-float(y['CI_low'])],[float(y['CI_high'])-float(y['paired_difference'])]],fmt=mark,color=c,ms=5,alpha=.8,capsize=2,label=f'{panel}: {method}' if kind=='foot_drift' else None)
 ax.axvline(0,color='k',lw=.6);ax.axhline(0,color='k',lw=.6);ax.set_title(kind.replace('_',' '));ax.grid(alpha=.2)
for ax in axs[:,0]:ax.set_ylabel('Δ whole-body horizontal velocity RMSE (m/s)')
for ax in axs[-1,:]:ax.set_xlabel('Δ prescribed STICK support RMS speed (m/s)')
handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=7);fig.tight_layout(rect=(0,.1,1,1));fig.savefig(R/'stage4_sticking_vs_collateral.png',dpi=170);plt.close(fig)

# Local first-order velocity gradient: compare -J_D J_D^T g with direct motion-space -g,
# each normalized to the same 0.01 latent RMS step (direct path rescaled to same world-joint RMS).
fig,axs=plt.subplots(2,2,figsize=(11,7),sharex=True)
for col,panel in enumerate(('archived','diagnostic')):
 rr=[x for x in grad[panel] if x['component']=='velocity' and x['kind'] in ('foot_drift','root_drift','foot_jitter','root_jitter')]
 cats=('foot_drift','root_drift','foot_jitter','root_jitter');xs=np.arange(4);width=.18
 for ax,row in ((axs[0,col], [('root_delta_rms_m','AE root','#386cb0'),('direct_root_delta_rms_m','direct root','#7fc97f')]),(axs[1,col],[('episode_relative_support_velocity_delta_rms_m_s','AE rel support v','#fdb462'),('direct_relative_support_velocity_delta_rms_m_s','direct rel support v','#ef3b2c')])):
  for k,(field,label,color) in enumerate(row):
   vals=[np.mean([float(x[field]) for x in rr if x['kind']==c]) for c in cats]
   ax.bar(xs+(k-.5)*width*1.3,vals,width*1.3,label=label,color=color)
  axs[0,col].set_title(panel);axs[1,col].set_xticks(xs);axs[1,col].set_xticklabels(cats,rotation=25,ha='right')
  for ax in axs[:,col]:ax.grid(axis='y',alpha=.2)
axs[0,0].set_ylabel('RMS root displacement change (m)');axs[1,0].set_ylabel('RMS support velocity change (m/s)');axs[0,1].legend(fontsize=8);fig.tight_layout();fig.savefig(R/'stage4_gradient_root_relative.png',dpi=170);plt.close(fig)

# Temporal locality and global collateral change relative to the same proximal control.
fig,ax=plt.subplots(figsize=(8,4.5));methods=('prox_velocity_only','prox_velocity_local_tokens','prox_full_physics')
for panel,marker in [('archived','o'),('diagnostic','s')]:
 for j,m in enumerate(methods):
  a=get(paired,panel=panel,kind='foot_drift',method=m,metric='clean_world_vel_rmse_h_all');b=get(paired,panel=panel,kind='foot_drift',method=m,metric='initialAE_outside_interval_max_excursion_m')
  if a and b and b['paired_difference']!='nan':ax.scatter(float(a['paired_difference']),float(b['paired_difference']),marker=marker,s=55,label=f'{panel} {m}')
ax.axvline(0,color='k',lw=.6);ax.axhline(0,color='k',lw=.6);ax.set_xlabel('Δ whole-body horizontal velocity RMSE vs proximal control (m/s)');ax.set_ylabel('Δ max outside-episode excursion vs proximal control (m)');ax.grid(alpha=.2);ax.legend(fontsize=7);fig.tight_layout();fig.savefig(R/'stage4_temporal_locality.png',dpi=170);plt.close(fig)
print('wrote Stage 4 figures')

# Mean (source/sign first) optimization curves from the compact per-source traces.
fig,axs=plt.subplots(2,2,figsize=(10,7),sharex=True)
methods=('prox_full_physics','prox_velocity_only','prox_velocity_local_tokens','latent_proximity_full_physics','oracle_clean_proximity_full_physics')
for row,panel in enumerate(('archived','diagnostic')):
 with gzip.open(R/f'stage4_{panel}_per_source.csv.gz','rt',newline='') as f:trace=list(csv.DictReader(f))
 for method in methods:
  for kind,ls in (('foot_drift','-'),('foot_jitter','--')):
   q=[x for x in trace if x['method']==method and x['kind']==kind]
   steps=sorted({int(x['step']) for x in q})
   for col,field in ((0,'clean_target_stick_support_speed_rms_m_s'),(1,'clean_world_vel_rmse_h_all')):
    ys=[]
    for step in steps:
     vals=[float(x[field]) for x in q if int(x['step'])==step and x[field] not in ('nan','')]
     ys.append(np.mean(vals) if vals else np.nan)
    axs[row,col].plot(steps,ys,linestyle=ls,marker='.',ms=3,color=colors[method])
 axs[row,0].set_ylabel(panel);axs[row,0].set_ylabel(panel+'\nSTICK RMS speed (m/s)');axs[row,1].set_ylabel('Horizontal velocity RMSE (m/s)')
 for ax in axs[row]:ax.grid(alpha=.2)
axs[-1,0].set_xlabel('Latent Adam steps');axs[-1,1].set_xlabel('Latent Adam steps')
handles=[Line2D([0],[0],color=c,label=m) for m,c in colors.items()]+[Line2D([0],[0],color='black',linestyle='-',label='foot drift'),Line2D([0],[0],color='black',linestyle='--',label='foot jitter')]
fig.legend(handles=handles,loc='lower center',ncol=4,fontsize=7);fig.tight_layout(rect=(0,.1,1,1));fig.savefig(R/'stage4_optimization_trajectories.png',dpi=170);plt.close(fig)
