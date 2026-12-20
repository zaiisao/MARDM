"""Pooled duration distributions and paired source-level prior/teacher gaps."""
import json,gzip
from pathlib import Path
import numpy as np
OUT=Path(__file__).parent
def main():
    raw=json.load(gzip.open(OUT/'source_results.json.gz','rt'))
    ids=json.loads((OUT.parent/'region_balanced_contact_training/training_manifest.json').read_text())['val_ids']
    groups={}
    for j,mid in enumerate(ids):groups.setdefault(mid.removeprefix('M'),[]).append(j)
    result={}
    for stage in (1,2):
        rows=[raw[f'{seed}_stage{stage}']['val'] for seed in (3407,3408,3409)]
        out={}
        for resolution in ('seven','physical','ground'):
            v={}
            for side in ('prior','posterior'):
                hist=np.sum([r[side][resolution]['duration_hist'] for seed in rows for r in seed],axis=0)
                cumulative=np.cumsum(hist)/hist.sum()
                v[side]=dict(episodes=int(hist.sum()),duration_frames_q=[int(np.searchsorted(cumulative,q)) for q in (.1,.5,.9)],
                    short_fraction=float(hist[1:3].sum()/hist.sum()),hist=hist.tolist())
            for metric in ('transitions_per_second','short_fraction','rapid_reversals_per_second'):
                diff=np.array([[r['prior'][resolution][metric]-r['posterior'][resolution][metric] for r in seed] for seed in rows])
                grouped=np.array([diff[:,idx].mean() for idx in groups.values()])
                rng=np.random.default_rng(123);boot=grouped[rng.integers(len(grouped),size=(2000,len(grouped)))].mean(1)
                v[metric+'_prior_minus_posterior']=dict(mean=float(grouped.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())
            out[resolution]=v
        result[f'stage{stage}']=out
    (OUT/'duration_audit.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
