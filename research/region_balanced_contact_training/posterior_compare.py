"""Check whether apparent prior improvements coincide with posterior collapse."""
import json
from pathlib import Path
import numpy as np
import torch
from research.region_balanced_contact_training.train import STORE,SEEDS,data_cache,build
from research.region_balanced_contact_training.eval_prior import posterior_logs,n,safe_log
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import compute_feature_stats,make_batch

@torch.no_grad()
def main():
    torch.set_num_threads(2);d='cuda:0'
    train,val=data_cache(d);feat,sd=compute_feature_stats(train);mean,cov,*_=load_smpl_buffers()
    out={}
    for seed in SEEDS:
        models={}
        for arm in 'ABC':
            for stage in (1,2):
                m=build(arm,mean,cov,feat,sd,d).eval()
                m.load_state_dict(torch.load(STORE/f'{arm}_stage{stage}_{seed}.pt',map_location=d,weights_only=True))
                models[arm+str(stage)]=m
        stats={k:[] for k in models}
        for start in range(0,len(val['lens']),16):
            ids=list(range(start,min(start+16,len(val['lens']))))
            a,z,l,s,txt=make_batch(val,ids,d);lens=l.cpu().numpy()
            outputs={}
            for key,m in models.items():
                g=m.smpl_mean[s];f,e=m.compatibility(a,z,g,l)
                ini,edge=m.contact_prior(txt,g,s,a.shape[1])
                ini,edge,f,e=map(n,(ini,edge,f,e))
                outputs[key]=posterior_logs(ini,f,edge+e,lens)
            rg,rx,rlg,rlc=outputs['A1']
            for key,(g,x,lg,lc) in outputs.items():
                for i,L in enumerate(lens):
                    L=int(L);gg=g[i,:L];xx=x[i,:L-1]
                    refg=rg[i,:L];refx=rx[i,:L-1]
                    kl0=(refg[0]*(rlg[i,0]-lg[i,0])).sum()
                    klt=(refx*(rlc[i,:L-1]-lc[i,:L-1])).sum()
                    stats[key].append(dict(ground=float(gg[:,1:].sum()/L),
                      switch=float((xx.sum((-1,-2))-np.trace(xx,axis1=-2,axis2=-1)).mean()),
                      entropy=float(-(gg*lg[i,:L]).sum()/L),
                      reference_to_own_kl=float((kl0+klt)/L),
                      occupancy=gg.mean(0).tolist()))
        for key,rows in stats.items():
            out[key+'_'+str(seed)]={k:np.mean([r[k] for r in rows],0).tolist() for k in rows[0]}
    (Path(__file__).parent/'posterior_comparison.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
