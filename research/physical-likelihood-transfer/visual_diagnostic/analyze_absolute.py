#!/usr/bin/env python3
"""Absolute compliance tables and distributions from the frozen 64-motion outputs."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent
rows=[json.loads(s) for s in (ROOT/'per_motion_results.jsonl').read_text().splitlines()]
rng=np.random.default_rng(88021)
def boot(v,n=4000):
 v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float)
 if not len(v):return None
 b=v[rng.integers(0,len(v),size=(n,len(v)))].mean(axis=1)
 return [float(np.percentile(b,2.5)),float(np.percentile(b,97.5))]
def getter(r,k):
 if k.startswith('nllsum_'):return r['nll_sequence_sum_nats'][k[7:]]
 if k.startswith('nllobs_'):return r['nll_per_valid_observation_nats'][k[7:]]
 if k.startswith('quadobs_'):return r['quadratic_per_valid_observation'][k[8:]]
 if k.startswith('stick_'):return r['sticking_speed_cm_s'][k[6:]]
 if k.startswith('exceed_'):return r['sticking_speed_exceedance_fraction'][k[7:]]
 if k.startswith('episode_disp_'):return r['sticking_episode_net_displacement_cm'][k[13:]]
 if k.startswith('height_stick_'):return r['sticking_support_height_mm'][k[13:]]
 if k=='episode_path_cm':return r['sticking_cumulative_path_cm']
 return r[k]
metrics=['nllsum_height','nllsum_pitch','nllsum_velocity','nllsum_total','nllobs_height','nllobs_pitch','nllobs_velocity','nllobs_total','quadobs_height','quadobs_pitch','quadobs_velocity','stick_mean','stick_rms','stick_median','stick_p90','stick_p95','exceed_2','exceed_5','exceed_10','exceed_20','episode_disp_mean','episode_path_cm','height_stick_mean','height_stick_rms','root_mean_speed_m_s','root_path_length_m','root_relative_joint_velocity_rms_m_s','low_frequency_foot_drift_cm_s','high_frequency_foot_jitter_cm','root_foot_cancellation']
# Select the requested comparable sources, average seeds within each motion, bootstrap motion IDs.
groups={}
for r in rows:
 if r['calibration']!='J3_common':continue
 if r['condition_mode']=='teacher_conditioned' and r['source'] in ('recorded_ground_truth','AE_reconstruction'):
  label='Recorded ground truth' if r['source']=='recorded_ground_truth' else 'AE reconstruction'
 elif r['source']=='full_MAR_generation':
  label=f"{r['generator_checkpoint']} CFG {r['CFG']:g}"
 else:continue
 cond=r['condition_mode'];groups.setdefault((cond,label),{}).setdefault(r['panel_index'],[]).append(r)

def pack(by):
 out={'n_motions':len(by)}
 for m in metrics:
  vals=[]
  for arr in by.values():
   v=[getter(r,m) for r in arr];v=[x for x in v if x is not None and np.isfinite(x)]
   if v:vals.append(float(np.mean(v)))
  out[m]={'mean':float(np.mean(vals)) if vals else None,'median':float(np.median(vals)) if vals else None,'ci95':boot(vals),'n':len(vals)}
 return out
teacher_order=['Recorded ground truth','AE reconstruction','P0 CFG 1','J3 CFG 1','P0 CFG 4.5','J3 CFG 4.5']
text_order=['P0 CFG 1','J3 CFG 1','P0 CFG 4.5','J3 CFG 4.5']
absolute={'method':'Two seeds averaged within each source motion, then motion bootstrap. NLL sequence sum reported in nats/sequence and normalized NLL per physical observation. Gaussian constants retained in NLL. Quadratic residual energy excludes constants.','teacher_conditioned':{},'text_prior':{},'text_prior_reference_anchor_note':'Recorded and AE reference anchors use the shared teacher-conditioned geometry/contact plans, not text-prior contact plans. They are descriptive physical-motion baselines.'}
for label in teacher_order:absolute['teacher_conditioned'][label]=pack(groups.get(('teacher_conditioned',label),{}))
for label in text_order:absolute['text_prior'][label]=pack(groups.get(('text_prior',label),{}))
# Explicitly retain shared-plan reference anchors beside deployment generations.
for label in ('Recorded ground truth','AE reconstruction'):absolute['text_prior'][label+' (teacher-plan reference anchor)']=pack(groups.get(('teacher_conditioned',label),{}))
(OUT/'absolute_compliance.json').write_text(json.dumps(absolute,indent=2,allow_nan=False)+'\n')
# Human-readable markdown and tidy long CSV.
with (OUT/'absolute_compliance.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['condition_family','source','metric','mean_over_motions','median_over_motions','bootstrap95_low','bootstrap95_high','n_motions'])
 for fam,tab in (('teacher_conditioned',absolute['teacher_conditioned']),('text_prior',absolute['text_prior'])):
  for src,d in tab.items():
   for metric,x in d.items():
    if not isinstance(x,dict):continue
    ci=x['ci95'] or [None,None];w.writerow([fam,src,metric,x['mean'],x['median'],ci[0],ci[1],x['n']])
# Category results for all requested generation arms.
cat={}
for (cond,label),by in groups.items():
 if label in ('Recorded ground truth','AE reconstruction'):continue
 cat[f'{cond}|{label}']={}
 for c in sorted({arr[0]['category'] for arr in by.values()}):
  cat[f'{cond}|{label}'][c]=pack({pid:arr for pid,arr in by.items() if arr[0]['category']==c})
(OUT/'category_compliance.json').write_text(json.dumps(cat,indent=2,allow_nan=False)+'\n')
# Compact category CSV of absolute NLL, quadratic energy, sticking speed, root/local movement.
with (OUT/'category_compliance.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['condition','source','category','n_motions','nll_obs_total','quadratic_total_obs','sticking_mean_cm_s','sticking_p95_cm_s','root_speed_m_s','local_joint_velocity_rms_m_s'])
 for k,cs in cat.items():
  cond,src=k.split('|',1)
  for c,d in cs.items():
   w.writerow([cond,src,c,d['n_motions'],d['nllobs_total']['mean'],sum(d[f'quadobs_{q}']['mean'] for q in ('height','pitch','velocity')),d['stick_mean']['mean'],d['stick_p95']['mean'],d['root_mean_speed_m_s']['mean'],d['root_relative_joint_velocity_rms_m_s']['mean']])
# Read compact frame arrays and build empirical distributions, all frame values retained.
arr=np.load(ROOT/'frame_level_physical_residuals.npz',allow_pickle=False);recidx=arr['record_index'];cdf={}
for i,r in enumerate(rows):
 if r['calibration']!='J3_common':continue
 if r['source'] in ('recorded_ground_truth','AE_reconstruction'):
  label='GT' if r['source']=='recorded_ground_truth' else 'AE'
 elif r['source']=='full_MAR_generation':label=f"{r['condition_mode'][:1]} {r['generator_checkpoint']} CFG{r['CFG']:g}"
 else:continue
 ids=np.flatnonzero(recidx==i)
 if not len(ids):continue
 q=int(ids[0]);valid=arr['valid_velocity'][q].astype(bool)&(arr['transition_class'][q]==0)
 vals=arr['velocity_speed_cm_s'][q][valid]
 if vals.size:cdf.setdefault(label,[]).extend(vals.tolist())
fig,ax=plt.subplots(figsize=(9,5))
for n,v in sorted(cdf.items()):
 x=np.sort(np.asarray(v,float));ax.plot(x,np.arange(1,len(x)+1)/len(x),label=n,lw=1.2)
ax.set(xlabel='Prescribed persistent-sticking support speed (cm/s)',ylabel='Empirical CDF',title='Absolute sticking-speed distributions, common J3 likelihood');ax.set_xlim(left=0);ax.set_ylim(0,1);ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(OUT/'sticking_speed_ecdf.png',dpi=160);plt.close(fig)
# Category distributions of absolute J3 residual energy and movement.
fig,axs=plt.subplots(1,2,figsize=(12,4.8))
for ax,fam in zip(axs,('teacher_conditioned','text_prior')):
 sub=[r for r in rows if r['source']=='full_MAR_generation' and r['condition_mode']==fam and r['generator_checkpoint']=='J3' and r['CFG']==1.0 and r['calibration']=='J3_common']
 cats=sorted({r['category'] for r in sub});vals=[[sum(r['quadratic_per_valid_observation'].values()) for r in sub if r['category']==c] for c in cats]
 ax.boxplot(vals,showfliers=True);ax.set_xticks(range(1,len(cats)+1));ax.set_xticklabels(cats,rotation=35);ax.tick_params(axis='x',labelsize=8);ax.set_ylabel('Quadratic physical residual energy / valid observation');ax.set_title(f'J3 CFG 1 • {fam.replace("_"," ")}');ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(OUT/'category_absolute_residuals.png',dpi=160);plt.close(fig)
# Absolute coordinated-motion diagnostic against true reference values.
fig,ax=plt.subplots(figsize=(7,5));colors=plt.cm.tab10(np.linspace(0,1,len(sorted({r['category'] for r in rows}))))
for col,c in zip(colors,sorted({r['category'] for r in rows})):
 sub=[r for r in rows if r['source']=='full_MAR_generation' and r['condition_mode']=='text_prior' and r['generator_checkpoint']=='J3' and r['CFG']==1.0 and r['calibration']=='J3_common' and r['category']==c]
 if sub:ax.scatter([r['root_mean_speed_m_s'] for r in sub],[r['sticking_speed_cm_s']['mean'] for r in sub],label=c,s=18,alpha=.65,color=col)
ax.set(xlabel='Root mean speed (m/s)',ylabel='Mean prescribed-sticking support speed (cm/s)',title='Absolute J3 CFG 1 text-prior movement and sticking speed');ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(OUT/'sticking_vs_root_speed.png',dpi=160);plt.close(fig)
print('absolute compliance outputs written',len(rows),'records')
