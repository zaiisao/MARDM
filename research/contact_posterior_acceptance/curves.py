"""Plot conditional sticking mass against independent multi-frame displacement."""
import json,gzip
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent
def main():
    fig,axes=plt.subplots(2,1,figsize=(9,7),constrained_layout=True)
    out={}
    for ax,root in zip(axes,(ROOT,ROOT/'expanded')):
        raw=json.load(gzip.open(root/'cases.json.gz','rt'))
        label=root.name;out[label]={}
        for stage in (1,2):
            rows=[r for k,v in raw.items() if k.endswith(f'stage{stage}') for r in v]
            for window in (50,200,500):
                key=f'point1_{window}ms';groups=defaultdict(lambda:np.zeros((2,7)))
                for r in rows:
                    if key not in r['displacement_curve']:continue
                    c=r['displacement_curve'][key]
                    groups[r['source'].removeprefix('M')]+=np.array([c['ground'],c['stick']])
                a=np.array(list(groups.values()));s=a.sum(0)
                rng=np.random.default_rng(54)
                # Draw in batches to bound memory.
                b=np.concatenate([a[rng.integers(len(a),size=(100,len(a)))].sum(1) for _ in range(20)])
                prob=s[1]/np.maximum(s[0],1e-12)
                ci=np.quantile(b[:,1]/np.maximum(b[:,0],1e-12),[.025,.975],axis=0)
                out[label][f'stage{stage}_{window}ms']=dict(ground_weight=s[0].tolist(),stick_probability=prob.tolist(),ci95=ci.tolist())
                if stage==2:
                    ax.plot(range(7),prob,marker='o',label=f'{window} ms')
                    ax.fill_between(range(7),ci[0],ci[1],alpha=.12)
        ax.set_title('Original panel' if root==ROOT else 'Category-enriched panel')
        ax.set_xticks(range(7));ax.set_xticklabels(['0–1','1–2','2–5','5–10','10–20','20–50','50+'])
        ax.set_ylim(0,1);ax.set_ylabel('P(stick | grounded, bin)');ax.legend()
        ax.set_xlabel('Pad net displacement / window (cm/s)')
    fig.savefig(ROOT/'displacement_curves.png',dpi=140);plt.close(fig)
    (ROOT/'curves.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
