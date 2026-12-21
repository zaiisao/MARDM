"""Plot teacher and native learning curves without smoothing evaluation points."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.direct_only_contact_conditioning_training.train import HERE

def main():
    r=json.loads((HERE/'paired_results.json').read_text())['learning']
    out=HERE/'figures';out.mkdir(exist_ok=True)
    steps=[0,100,500,1000,2000]
    fig,axes=plt.subplots(1,3,figsize=(11,3.2))
    for t in ('0','12','25','49'):
        axes[0].plot(steps,[r[str(s)][t]['correct']['mean'] for s in steps],marker='o',label='t='+t)
    axes[0].set(title='Teacher-forced MSE',xlabel='Updates');axes[0].legend(fontsize=7)
    for ax,key in zip(axes[1:],('contact_event_f1_100ms','swing_speed_m_s')):
        ss=[1000,2000]
        ax.errorbar(ss,[r[str(s)]['native']['correct'][key]['mean'] for s in ss],
          yerr=[[r[str(s)]['native']['correct'][key]['mean']-r[str(s)]['native']['correct'][key]['ci95'][0] for s in ss],
                [r[str(s)]['native']['correct'][key]['ci95'][1]-r[str(s)]['native']['correct'][key]['mean'] for s in ss]],marker='o',capsize=3)
        ax.set(title=key.replace('_',' '),xlabel='Updates')
    fig.tight_layout();fig.savefig(out/'learning.png',dpi=150);plt.close(fig)
    log=[json.loads(x) for x in (HERE/'training_log.jsonl').read_text().splitlines()]
    fig,ax=plt.subplots(figsize=(7,3))
    for key in ('native','paired'):
        vals=[r[key] for r in log];n=100
        ax.plot(np.arange(n,len(vals)+1,n),[np.mean(vals[i-n:i]) for i in range(n,len(vals)+1,n)],label=key)
    ax.set(xlabel='Updates',ylabel='Mean loss in 100-update blocks');ax.legend()
    fig.tight_layout();fig.savefig(out/'training.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
