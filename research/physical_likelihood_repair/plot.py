"""Create plots from frozen evaluation summaries, without refitting."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--split',default='test');a=p.parse_args()
    root=Path(__file__).parent
    data=json.loads((root/'results'/a.split/'summary.json').read_text())
    figdir=root/'figures';figdir.mkdir(exist_ok=True)
    names=list(data['3407'])
    values=np.array([[data[s][n]['level']['metrics']['regional_macro_f1'] for n in names] for s in data])
    fig,ax=plt.subplots(figsize=(10,4))
    ax.bar(np.arange(len(names)),values.mean(0),yerr=values.std(0),color='steelblue')
    ax.set_xticks(np.arange(len(names)));ax.set_xticklabels(names,rotation=55,ha='right');ax.set_ylabel('Level-ground regional macro-F1')
    ax.set_ylim(0,1);fig.tight_layout();fig.savefig(figdir/f'{a.split}_ablations.png',dpi=150);plt.close(fig)
    selected=['original','region_uniform','height_velocity','height_velocity_no_pitch']
    fig,axs=plt.subplots(1,len(selected),figsize=(12,3))
    for ax,n in zip(axs,selected):
        cm=np.array(data['3407'][n]['level']['metrics']['regional_confusion'])
        ax.imshow(cm/np.maximum(cm.sum(1,keepdims=True),1),vmin=0,vmax=1,cmap='Blues')
        for i in range(3):
            for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8)
        ax.set_title(n,fontsize=9);ax.set_xticks(range(3));ax.set_xticklabels(['air','flat','ant']);ax.set_yticks(range(3));ax.set_yticklabels(['air','flat','ant'])
        ax.set_xlabel('Predicted')
    fig.tight_layout();fig.savefig(figdir/f'{a.split}_confusions.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
