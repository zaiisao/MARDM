"""Compact tables and geometry plots from recorded evaluation outputs."""
import json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).parent
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    result={}
    for split in ('dev','test'):
        raw=json.loads((ROOT/'results'/split/'summary.json').read_text())
        result[split]={}
        for name in raw['3407']:
            entry={}
            for scope in ('level','stairs','all'):
                ms=[raw[s][name][scope]['metrics'] for s in raw]
                if not ms[0]:continue
                keys=('regional_macro_f1','binary_f1','balanced_accuracy','precision','recall',
                      'brier','nll','compatible_mass','entropy','stick_fraction','slide_fraction')
                entry[scope]={'mean_across_seeds':{k:float(np.mean([m[k] for m in ms])) for k in keys},
                    'windows':ms[0]['windows'],
                    'paired_vs_original_by_seed':{s:raw[s][name][scope]['paired_vs_original'] for s in raw}}
            result[split][name]=entry
    paths=['/disk3/jaehoon/underpressure_supervised_20261220/dataset_20hz.pt']
    for seed in (3407,3408,3409):
        paths.extend([f'/disk3/jaehoon/fixed_geometry_contact_20261220/C_det_smpl_mean_seed{seed}.pt',
          f'/disk3/jaehoon/underpressure_supervised_20261220/B_supervised_seed{seed}.pt',
          f'/disk3/jaehoon/underpressure_supervised_20261220/D_unsupervised_seed{seed}.pt'])
    result['artifacts']=[dict(path=p,sha256=digest(p)) for p in paths]
    result['interpretation']='No new calibration was run. Variants are frozen compatibility potentials. Paired intervals resample sequences within the exposed subjects, separately per seed.'
    (ROOT/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    geo=json.loads((ROOT/'results/test/physical.json').read_text())['categories']
    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for c,label in [('0','unloaded'),('1','flat'),('2','anterior'),('3','heel only')]:
        q=np.array(geo[c]['quantiles'])*1000
        x=np.arange(3)
        axs[0].plot(x,q[2],marker='o',label=label)
        axs[0].fill_between(x,q[1],q[3],alpha=.10)
        v=geo[c]['horizontal_speed_m_s']
        axs[1].plot(x,v['quantiles'][1],marker='o',label=label)
    for ax in axs:ax.set_xticks(range(3));ax.set_xticklabels(['heel','pad','tip'])
    axs[0].set_ylabel('Height, mm (median and 5–95%)')
    axs[1].set_ylabel('Horizontal speed, m/s (median)')
    axs[1].legend(fontsize=8);fig.tight_layout()
    fig.savefig(ROOT/'figures/test_geometry.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
