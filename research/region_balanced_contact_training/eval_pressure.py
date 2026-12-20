"""Evaluation-only retargeted pressure metrics. No captions or learned prior are supplied."""
import gzip,json
from pathlib import Path
import numpy as np
import torch
from models.foot_contact.likelihood import PhysicalObservationLikelihood
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.region_balanced_contact_training.train import STORE,SEEDS
from research.region_balanced_contact_training.pressure_metrics import posterior,score,summary,bootstrap

ROOT=Path(__file__).parent

def main():
    torch.set_num_threads(2);d='cuda:0'
    data=torch.load(STORE/'underpressure_retargeted.pt',map_location='cpu',weights_only=False)['test']
    geom=load_smpl_buffers()[0].to(d);all_rows={}
    with torch.no_grad():
        for seed in SEEDS:
            results={}
            for arm in ('A','B','C'):
                sd=torch.load(STORE/f'{arm}_stage1_{seed}.pt',map_location=d,weights_only=True)
                lik=PhysicalObservationLikelihood().to(d).eval()
                lik.load_state_dict({k:v for k,v in sd.items() if k in dict(lik.named_parameters())})
                for prior,q in [('uniform7',np.ones(7)/7),('region_uniform',np.array([1/3,1/6,1/6,1/12,1/12,1/12,1/12]))]:
                    rows=[]
                    for start in range(0,len(data),64):
                        ws=data[start:start+64]
                        an=torch.stack([w['ankle'] for w in ws]).to(d);to=torch.stack([w['toe'] for w in ws]).to(d)
                        side=torch.tensor([w['side'] for w in ws],device=d)
                        lens=torch.tensor([w['len'] for w in ws],device=d)
                        f,e=lik.compatibility(an,to,geom[side],lens)
                        gam,xi,_=posterior(np.log(q),np.broadcast_to(np.log(q),(7,7)),
                                           f.double().cpu().numpy(),e.double().cpu().numpy())
                        rows.extend(score(w,g,x) for w,g,x in zip(ws,gam,xi))
                    results[arm+'_'+prior]=rows
                    print(seed,arm,prior,len(rows),flush=True)
            all_rows[str(seed)]=results
    with gzip.open(ROOT/'pressure_cases.json.gz','wt') as f:json.dump(all_rows,f,separators=(',',':'))
    out={}
    for seed,models in all_rows.items():
        out[seed]={}
        for name,rows in models.items():
            out[seed][name]={}
            for scope,selected in [('level',[r for r in rows if not r['stairs']]),('stairs',[r for r in rows if r['stairs']]),('all',rows)]:
                base=[r for r in models['A_uniform7'] if scope=='all' or r['stairs']==(scope=='stairs')]
                out[seed][name][scope]=dict(metrics=summary(selected),paired_vs_A_uniform7=bootstrap(selected,base),
                  subjects={s:summary([r for r in selected if r['subject']==s]) for s in sorted(set(r['subject'] for r in selected))})
    (ROOT/'pressure_results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
