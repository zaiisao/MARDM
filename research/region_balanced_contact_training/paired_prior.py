"""Paired source bootstrap for prior comparisons on the fixed validation panel."""
import gzip,json
from pathlib import Path
import numpy as np
P=Path(__file__).parent
SEEDS=(3407,3408,3409)
KEYS=('reference_sequence_kl','own_sequence_kl','reference_marginal_kl',
      'reference_reverse_marginal_kl','text_advantage','prior_switch','prior_ground')

def main():
    with gzip.open(P/'prior_cases.json.gz','rt') as f:cases=json.load(f)
    rng=np.random.default_rng(20261221);out={}
    for stage in (1,2):
        for arm in 'BC':
            per=[]
            for seed in SEEDS:
                a=cases[f'A_stage{stage}_{seed}'];b=cases[f'{arm}_stage{stage}_{seed}']
                assert [(r['source'],r['side']) for r in a]==[(r['source'],r['side']) for r in b]
                ids=sorted(set(r['source'] for r in a))
                per.append([[np.mean([y[k]-x[k] for x,y in zip(a,b) if x['source']==i])
                             for k in KEYS] for i in ids])
            # Average seeds within source before resampling sources.
            d=np.mean(per,axis=0);ix=rng.integers(len(d),size=(2000,len(d)))
            boot=d[ix].mean(1)
            out[f'{arm}_minus_A_stage{stage}']={k:dict(delta=float(d[:,j].mean()),
              ci95=np.quantile(boot[:,j],[.025,.975]).tolist(),n_sources=len(d),
              seed_deltas=np.mean(per,axis=1)[:,j].tolist()) for j,k in enumerate(KEYS)}
    (P/'paired_prior_results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
