#!/usr/bin/env python3
import numpy as np,pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
R=Path(__file__).parent/'results'; rng=np.random.default_rng(3407)
d=pd.read_csv(R/'stage5_natural_per_source.csv.gz')
metrics=['pred_target_stick_rms','clean_pred_target_stick_rms','corrupt_pred_world_pos_rmse','clean_input_world_pos_rmse','pred_body_horizontal_vel_rmse','clean_pred_body_horizontal_vel_rmse','pred_root_traj_rmse','clean_pred_root_traj_rmse','support_corruption_retained_projection','root_corruption_retained_projection','relative_foot_corruption_retained_projection','ae_corruption_support_rms','denoised_pair_support_rms']
# Sign and repeated-noise observations are first aggregated within each source.
per=d[d.kind!='clean'].groupby(['panel','source','kind','context','t'],as_index=False)[metrics].mean()
per['paired_stick_delta']=per.pred_target_stick_rms-per.clean_pred_target_stick_rms
per['paired_position_error_delta']=per.corrupt_pred_world_pos_rmse-per.clean_input_world_pos_rmse
per['paired_body_velocity_error_delta']=per.pred_body_horizontal_vel_rmse-per.clean_pred_body_horizontal_vel_rmse
per['paired_root_traj_error_delta']=per.pred_root_traj_rmse-per.clean_pred_root_traj_rmse
out=[]
for keys,g in per.groupby(['panel','kind','context','t']):
 for metric in ['paired_stick_delta','paired_position_error_delta','paired_body_velocity_error_delta','paired_root_traj_error_delta','pred_body_horizontal_vel_rmse','pred_root_traj_rmse','support_corruption_retained_projection','root_corruption_retained_projection','relative_foot_corruption_retained_projection','ae_corruption_support_rms','denoised_pair_support_rms']:
  x=g[metric].dropna().to_numpy(); b=np.mean(rng.choice(x,(5000,len(x)),replace=True),axis=1) if len(x) else [np.nan]
  out.append(dict(panel=keys[0],kind=keys[1],context=keys[2],t=keys[3],metric=metric,sources=len(x),mean=float(np.mean(x)) if len(x) else np.nan,median=float(np.median(x)) if len(x) else np.nan,CI_low=float(np.quantile(b,.025)),CI_high=float(np.quantile(b,.975))))
pd.DataFrame(out).to_csv(R/'stage5_natural_aggregate.csv',index=False)
g=pd.read_csv(R/'stage5_gradient_per_source.csv.gz')
agg=[]
for keys,z in g.groupby(['panel','kind','context','t']):
 # average signs within source before bootstrap
 for metric in ['grad_recon_norm','grad_recon_corrupt_target_norm','cos_neg_corrupt_target_recovery','cos_corrupt_recon_phys','corrupt_target_gradient_norm_ratio','grad_phys_norm','grad_ratio','grad_velocity_norm','grad_height_norm','grad_pitch_norm','grad_penetration_norm','cos_velocity_recovery','cos_height_recovery','cos_pitch_recovery','cos_penetration_recovery','cos_recon_phys','cos_neg_recon_recovery','cos_neg_phys_recovery','cos_neg_total_recovery','cos_velocity_recovery','cos_nonvelocity_recovery']:
  src=z.groupby('source')[metric].mean().dropna().to_numpy();b=np.mean(rng.choice(src,(5000,len(src)),replace=True),axis=1) if len(src) else [np.nan]
  agg.append(dict(panel=keys[0],kind=keys[1],context=keys[2],t=keys[3],metric=metric,sources=len(src),mean=float(np.mean(src)) if len(src) else np.nan,median=float(np.median(src)) if len(src) else np.nan,CI_low=float(np.quantile(b,.025)),CI_high=float(np.quantile(b,.975))))
pd.DataFrame(agg).to_csv(R/'stage5_gradient_aggregate.csv',index=False)
# Compact plots: source paired STICK effect and recovery-direction alignment.
fig,ax=plt.subplots(figsize=(8,4.5))
for (panel,context,kind),q in per.groupby(['panel','context','kind']):
 if kind not in ('foot_drift','root_drift','foot_jitter','root_jitter'):continue
 z=q.groupby('t').paired_stick_delta.mean();ax.plot(z.index.to_numpy(),z.values,marker='o',alpha=.75,label=f'{panel}/{kind}/{context}')
ax.axhline(0,color='black',lw=.8);ax.set(xlabel='Training diffusion index',ylabel='Corrupt minus matched clean STICK RMS (m/s)',title='Natural frozen-denoiser corruption response');ax.legend(fontsize=5,ncol=2);fig.tight_layout();fig.savefig(R/'stage5_natural_stick_response.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4))
for (panel,kind),q in g.groupby(['panel','kind']):
 z=q.groupby('t').cos_neg_phys_recovery.mean();ax.plot(z.index.to_numpy(),z.values,marker='o',alpha=.7,label=f'{panel}/{kind}')
ax.axhline(0,color='black',lw=.8);ax.set(xlabel='Training diffusion index',ylabel='Cosine: negative physical gradient vs clean latent recovery',title='Physical-gradient alignment with known latent recovery');ax.legend(fontsize=6,ncol=2);fig.tight_layout();fig.savefig(R/'stage5_gradient_alignment.png',dpi=180);plt.close(fig)
print('wrote source-bootstrap aggregates and plots')

# Four-context gradient subset (8 sources/panel; signs averaged within source).
cp=R/'context_gradient_subset'/'stage5_gradient_per_source.csv.gz'
if cp.exists():
 c=pd.read_csv(cp); cr=[]
 for keys,z in c.groupby(['panel','kind','context','t']):
  for metric in ['grad_ratio','cos_recon_phys','cos_neg_phys_recovery','cos_neg_total_recovery','cos_neg_corrupt_target_recovery','cos_corrupt_recon_phys','grad_velocity_norm','grad_height_norm','grad_pitch_norm','grad_penetration_norm']:
   src=z.groupby('source')[metric].mean().dropna().to_numpy(); b=np.mean(rng.choice(src,(5000,len(src)),replace=True),axis=1) if len(src) else [np.nan]
   cr.append(dict(panel=keys[0],kind=keys[1],context=keys[2],t=keys[3],metric=metric,sources=len(src),mean=float(np.mean(src)) if len(src) else np.nan,CI_low=float(np.quantile(b,.025)),CI_high=float(np.quantile(b,.975))))
 pd.DataFrame(cr).to_csv(R/'stage5_context_gradient_aggregate.csv',index=False)
