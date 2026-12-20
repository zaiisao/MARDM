"""Compare both prior snapshots to the same frozen Stage I posterior."""
import json
from pathlib import Path
import numpy as np
import torch
from research.region_balanced_contact_training.train import STORE,SEEDS,data_cache,build
from research.region_balanced_contact_training.eval_prior import n,posterior_logs,compare,prior_marginals
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import compute_feature_stats,make_batch
OUT=Path(__file__).parent
@torch.no_grad()
def main():
    torch.set_num_threads(2);d='cuda:0';tr,va=data_cache(d)
    feat,sd=compute_feature_stats(tr);mean,cov,*_=load_smpl_buffers()
    allrows={}
    for seed in SEEDS:
        models=[]
        for stage in (1,2):
            m=build('A',mean,cov,feat,sd,d).eval()
            m.load_state_dict(torch.load(STORE/f'A_stage{stage}_{seed}.pt',map_location=d,weights_only=True))
            models.append(m)
        for split,ds,limit in [('train64',tr,128),('val',va,len(va['lens']))]:
            rows=[]
            for start in range(0,limit,16):
                ids=list(range(start,min(start+16,limit)))
                a,z,l,s,txt=make_batch(ds,ids,d);g=models[0].smpl_mean[s]
                f,e=models[0].compatibility(a,z,g,l)
                ti,te=models[0].contact_prior(txt,g,s,a.shape[1])
                q,x,lg,lc=posterior_logs(n(ti),n(f),n(te+e),l.cpu().numpy())
                for stage,m in enumerate(models,1):
                    i,t=map(n,m.contact_prior(txt,g,s,a.shape[1]))
                    stats=compare(q,x,i,t,prior_marginals(i,t),l.cpu().numpy(),lg,lc)
                    for j in range(len(ids)):
                        rows.append(dict(foot_index=ids[j],stage=stage,**{k:float(v[j]) for k,v in stats.items()}))
            allrows[f'{seed}_{split}']=rows
    import gzip
    with gzip.open(OUT/'convergence_cases.json.gz','wt') as f:json.dump(allrows,f,separators=(',',':'))
    summary={}
    for split in ('train64','val'):
        summary[split]={}
        for stage in (1,2):
            summary[split][str(stage)]={}
            for key,rows in allrows.items():
                if key.endswith('_'+split):
                    sel=[r for r in rows if r['stage']==stage]
                    summary[split][str(stage)][key]={k:float(np.mean([r[k] for r in sel])) for k in sel[0] if k not in ('stage','foot_index')}
    (OUT/'convergence.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
