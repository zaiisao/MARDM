"""Plot recorded raw proxy movement and logged gradient components."""
import json
from research.physical_likelihood_continuation.common import OUT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
m=json.loads((OUT/'monitor.json').read_text())
l=[json.loads(x) for x in (OUT/'train_log.jsonl').read_text().splitlines()]
fig,ax=plt.subplots(1,3,figsize=(13,3.5),constrained_layout=True)
for k in ('root_m_s','swing_m_s'):
    ax[0].plot([r['step'] for r in m],[r[k]/m[0][k] for r in m],marker='o',label=k)
ax[0].axhline(.5,color='gray',ls='--');ax[0].set_title('Movement relative to initial proxy');ax[0].legend()
ax[1].plot([r['step'] for r in m],[r['stick_cm_s'] for r in m],marker='o')
ax[1].set_title('Proxy sticking speed (cm/s)')
for k in ('height','pitch','velocity'):
    ax[2].plot([r['step'] for r in l],[r['component_gradients'][k]['norm'] for r in l],marker='o',label=k)
ax[2].set_yscale('log');ax[2].set_title('Unweighted component gradient L2');ax[2].legend()
for a in ax:a.set_xlabel('Additional updates')
fig.savefig(OUT/'figures/monitor.png',dpi=140)
