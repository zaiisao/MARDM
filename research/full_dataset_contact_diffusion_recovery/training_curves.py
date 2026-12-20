"""Plot recorded training and fixed-panel validation curves."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).parent
out=p/'figures';out.mkdir(exist_ok=True)
log=json.loads((p/'train_log.json').read_text());val=json.loads((p/'validation.json').read_text())
fig,ax=plt.subplots(1,3,figsize=(13,3.5),constrained_layout=True)
ax[0].plot([r['step'] for r in log],[r['loss'] for r in log],lw=.8)
ax[0].set_yscale('log');ax[0].set_title('Training MSE (logged every 25 updates)')
steps=sorted(map(int,val))
for k in ('correct','shifted','shuffled','absent'):
    ax[1].plot(steps,[np.mean([r[k] for r in val[str(s)]]) for s in steps],marker='o',label=k)
    if k!='correct':
        ax[2].plot(steps,[np.mean([r[k]-r['correct'] for r in val[str(s)]]) for s in steps],marker='o',label=k)
ax[1].set_yscale('log');ax[1].set_title('Held-out EMA reconstruction');ax[1].legend()
ax[2].axhline(0,color='gray',lw=.8);ax[2].set_title('Corrupted minus correct MSE');ax[2].legend()
for a in ax:a.set_xlabel('Optimizer updates')
fig.savefig(out/'training_curves.png',dpi=140)
