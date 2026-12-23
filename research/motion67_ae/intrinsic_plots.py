"""Compact convergence and frozen-latent convergence figures."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/motion67_ae/results/intrinsic';BASE=ROOT/'research/motion67_ae/results/offline/optimization_trajectories.csv';COL={'native':'#386cb0','cawd':'#f28e2b','motion67':'#7a5195','intrinsic':'#2ca25f'};ARMS=('native','cawd','motion67','intrinsic')
def read(p):return list(csv.DictReader(p.open()))
def main():
 s=read(OUT/'four_arm_summary.csv');steps=(1000,2000,5000,10000);metrics=[('rootvel','World root velocity RMSE (cm/s)'),('root_velocity_rmse_horizontal_cm_s','Horizontal root velocity RMSE (cm/s)'),('bone','Bone-length RMSE vs recording (cm)'),('world','World joint RMSE (cm)'),('rel','Root-relative joint RMSE (cm)'),('planted_speed_rms_cm_s','Planted support speed RMS (cm/s)')]
 fig,axs=plt.subplots(2,3,figsize=(15,8))
 for ax,(metric,label) in zip(axs.flat,metrics):
  for arm in ARMS:
   vals=[float(next(r for r in s if r['panel']=='primary' and int(r['step'])==st and r['arm']==arm)[metric]) for st in steps]
   ax.plot(steps,vals,marker='o',lw=1.7,label=arm,color=COL[arm])
  ax.set_xscale('log');ax.set_xticks(steps,[str(x) for x in steps]);ax.set_xlabel('AE updates');ax.set_ylabel(label);ax.grid(alpha=.25)
 axs[0,0].legend();fig.tight_layout();fig.savefig(OUT/'convergence.png',dpi=180);plt.close(fig)
 base=read(BASE);intr=read(OUT/'optimization_trajectories.csv');fig,axs=plt.subplots(2,2,figsize=(12,9),sharex='col')
 for col,mode in enumerate(('all_valid_tokens','mar_mask')):
  for row,obj in enumerate(('pure_sticking','preserve_lambda_1')):
   ax=axs[row,col]
   for arm,data in [('native',base),('cawd',base),('motion67',base),('intrinsic',intr)]:
    q=[r for r in data if r['arm']==arm and r['mask_mode']==mode and r['objective']==obj]
    if not q:continue
    last=max(int(r['iteration']) for r in q)
    y=[np.mean([float(r['stick_rms_cm_s']) for r in q if int(r['iteration'])==i]) for i in range(last+1)]
    ax.plot(range(last+1),y,color=COL[arm],label=arm)
   ax.set_title(f'{mode.replace("_"," ")} — {obj.replace("_"," ")}');ax.set_xlabel('latent optimizer step');ax.set_ylabel('absolute sticking RMS (cm/s)');ax.grid(alpha=.25)
 axs[0,0].legend();fig.tight_layout();fig.savefig(OUT/'optimization_convergence.png',dpi=180);plt.close(fig)
 print('wrote convergence and optimization curves')
if __name__=='__main__':main()
