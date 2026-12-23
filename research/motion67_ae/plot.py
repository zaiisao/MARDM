import argparse,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
 p=argparse.ArgumentParser();p.add_argument('--summary',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 data=json.load(open(a.summary))
 metrics=[('drift_err','Planted drift error (cm)'),('jitter_err','Planted jitter error (mm)'),('rootvel','Root velocity RMSE (cm/s)'),('bone','Bone-length RMSE (cm)'),('root_travel_m','Root travel (m)'),('body_speed_m_s','Body speed (m/s)')]
 fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
 for ax,(metric,title) in zip(axes.flat,metrics):
  for arm in ['native','cawd','motion67']:
   rr=[r for r in data['means'] if r['panel']=='primary' and r['arm']==arm and r['metric']==metric and r['mean'] is not None]
   rr.sort(key=lambda r:r['step'])
   ax.plot([r['step'] for r in rr],[r['mean'] for r in rr],marker='o',label=arm)
  ax.set_title(title);ax.set_xlabel('Updates');ax.grid(alpha=.25)
 axes[0,0].legend();fig.savefig(a.out,dpi=150)
if __name__=='__main__':main()
