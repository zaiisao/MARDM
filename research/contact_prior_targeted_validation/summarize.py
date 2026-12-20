"""Aggregate frozen diagnostics with canonical-source bootstrap intervals."""
import json,gzip
from pathlib import Path
import numpy as np
OUT=Path(__file__).parent
def dump(name,x):(OUT/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
    raw=json.load(gzip.open(OUT/'source_results.json.gz','rt'))
    manifest=json.loads((OUT.parent/'region_balanced_contact_training/training_manifest.json').read_text())
    result={'method':'Equal source weights; mirrored IDs grouped by removing M; seeds averaged within source. 2000 bootstrap resamples of canonical source. Metrics first averaged over 16 draws per foot, then feet. CI conditional on fitted seeds.',
      'sources':{},'stages':{},'paired_stage2_minus_stage1':{}}
    for split,ids in [('val',manifest['val_ids']),('train64',manifest['train_ids'][:64])]:
        groups={}
        for j,mid in enumerate(ids):groups.setdefault(mid.removeprefix('M'),[]).append(j)
        result['sources'][split]={'entries':len(ids),'canonical':len(groups)}
        def extract(row):
            out={k:row[k] for k in ('text_advantage','marginal_tv')}
            for model in ('prior','posterior'):
                for resolution in ('seven','physical','ground'):
                    v=row[model][resolution]
                    for metric in ('transitions_per_second','short_fraction','rapid_reversals_per_second'):
                        out[f'{model}_{resolution}_{metric}']=v[metric]
                    out[f'{model}_{resolution}_median_frames']=v['duration_frames_q'][1]
                for k,v in row[model]['bilateral'].items():out[f'{model}_bilateral_{k}']=v
            return out
        vals={}
        for stage in (1,2):
            byseed=[]
            for seed in (3407,3408,3409):
                rows=raw[f'{seed}_stage{stage}'][split]
                byseed.append([extract(r) for r in rows])
            keys=list(byseed[0][0])
            arr=np.array([[[r[k] for k in keys] for r in rows] for rows in byseed])
            grouped=np.array([arr[:,idx,:].mean((0,1)) for idx in groups.values()])
            vals[stage]=(grouped,keys)
            def ci(mat):
                rng=np.random.default_rng(123)
                draws=mat[rng.integers(len(mat),size=(2000,len(mat)))].mean(1)
                return {k:dict(mean=float(mat[:,i].mean()),ci95=np.quantile(draws[:,i],[.025,.975]).tolist()) for i,k in enumerate(keys)}
            result['stages'][f'{split}_stage{stage}']=ci(grouped)
            result['stages'][f'{split}_stage{stage}_by_seed']={str(seed):{k:float(np.mean([r[k] for r in rows])) for k in keys} for seed,rows in zip((3407,3408,3409),byseed)}
        result['paired_stage2_minus_stage1'][split]=ci(vals[2][0]-vals[1][0])
    dump('SUMMARY.json',result)
if __name__=='__main__':main()
