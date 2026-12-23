"""Paired per-bone inference and focused stratified plots."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'research/motion67_ae/results/offline'
def load(name):return list(csv.DictReader((D/name).open()))
def write(name,rows):
 if rows:
  with (D/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 bone=load('per_bone_motion.csv'); rng=np.random.default_rng(3407);paired=[]
 for pan in sorted(set(r['panel'] for r in bone)):
  for name in sorted(set(r['bone'] for r in bone)):
   for metric in ['length_rmse_mm','signed_length_bias_mm','temporal_sd_change_mm','residual_temporal_sd_mm']:
    for control in ['native','cawd']:
     a={(r['motion_id']):r for r in bone if r['panel']==pan and r['arm']=='motion67' and r['bone']==name and int(r['step'])==10000};b={(r['motion_id']):r for r in bone if r['panel']==pan and r['arm']==control and r['bone']==name and int(r['step'])==10000};ids=sorted(a.keys()&b.keys());v=np.array([float(a[i][metric])-float(b[i][metric]) for i in ids]);boots=v[rng.integers(0,len(v),(10000,len(v)))].mean(1)
     paired.append(dict(panel=pan,bone=name,contrast='motion67-'+control,metric=metric,n=len(v),mean_difference=float(v.mean()),ci95_low=float(np.quantile(boots,.025)),ci95_high=float(np.quantile(boots,.975))))
 write('per_bone_paired.csv',paired)
 # Per-bone physical error and signed-length bias on the primary panel.
 sub=[r for r in bone if r['panel']=='primary' and int(r['step'])==10000]
 names=list(dict.fromkeys(r['bone'] for r in sub));arms=['native','cawd','motion67']; colors={'native':'#386cb0','cawd':'#f28e2b','motion67':'#2ca25f'}
 fig,axs=plt.subplots(2,1,figsize=(16,9),sharex=True)
 for j,arm in enumerate(arms):
  vals=[];bias=[]
  for name in names:
   q=[r for r in sub if r['arm']==arm and r['bone']==name];vals.append(np.mean([float(x['length_rmse_mm']) for x in q]));bias.append(np.mean([float(x['signed_length_bias_mm']) for x in q]))
  axs[0].plot(names,vals,marker='o',label=arm,color=colors[arm]);axs[1].plot(names,bias,marker='o',label=arm,color=colors[arm])
 axs[0].set_ylabel('Bone-length RMSE (mm)');axs[1].set_ylabel('Signed mean length bias (mm)');axs[1].axhline(0,color='black',lw=.8);axs[1].set_xticks(range(len(names)),names,rotation=55,ha='right');axs[0].legend();axs[1].legend();axs[0].grid(alpha=.25);axs[1].grid(alpha=.25);fig.tight_layout();fig.savefig(D/'per_bone_errors.png',dpi=170);plt.close(fig)
 # Convergence by ground-truth speed and caption-derived motion type.
 strat=load('stratified_summary.csv')
 for field,title in [('gt_speed_bin_m_s','By ground-truth speed'),('motion_type','By caption-derived motion type')]:
  sub=[r for r in strat if r['panel']=='primary' and r['stratifier']==field and int(r['step'])==10000];labels=sorted(set(r['stratum'] for r in sub));fig,ax=plt.subplots(figsize=(11,5));width=.24;pos=np.arange(len(labels))
  for j,arm in enumerate(arms):
   yy=[next((float(r['root_velocity_rmse_horizontal_cm_s']) for r in sub if r['stratum']==lab and r['arm']==arm),np.nan) for lab in labels];ax.bar(pos+(j-1)*width,yy,width,label=arm,color=colors[arm])
  ax.set_xticks(pos,labels,rotation=25,ha='right');ax.set_ylabel('Horizontal root-velocity RMSE (cm/s)');ax.set_title(title);ax.grid(axis='y',alpha=.25);ax.legend();fig.tight_layout();fig.savefig(D/(('root_by_speed.png' if field=='gt_speed_bin_m_s' else 'root_by_motion_type.png')),dpi=170);plt.close(fig)
 print('wrote per-bone bootstrap and focused plots')
if __name__=='__main__':main()
