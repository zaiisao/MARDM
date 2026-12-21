"""Source-paired response to changed plans using saved native generations."""
import argparse,json
import torch
from research.physical_likelihood_continuation.common import STORE,OUT
from research.physical_likelihood_continuation.plots import collect
from research.full_dataset_contact_diffusion_recovery.figures import residuals
from research.physical_likelihood_continuation.prepare_results import boot

def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,default=500);a=p.parse_args()
    torch.set_num_threads(2);tag=f'{a.step:05d}_cfg1_n18'
    base=collect(STORE,tag,'correct');out={}
    for mode in ('shifted','shuffled','side_swapped','reversed'):
        alt=collect(STORE,tag+'_reversed' if mode=='reversed' else tag,mode);rows=[]
        for i in sorted(base.keys()&alt.keys()):
            w,g,s=base[i];v,gg,ss=alt[i]
            *_,p=residuals(w,g,s);*_,q=residuals(v,gg,ss)
            target=(ss!=0).float()-(s!=0).float();response=q.float()-p.float()
            den=float(target.square().sum())
            rows.append(dict(index=i,changed_frames=den,projection=None if not den else float((response*target).sum()/den),
                foot_projection=[None if float(target[f].square().sum())==0 else
                   float((response[f]*target[f]).sum()/target[f].square().sum()) for f in range(2)],
                unchanged_region_change=float(response[target==0].abs().mean()) if (target==0).any() else None))
        out[mode]=dict(rows=rows,projection=boot([r['projection'] for r in rows if r['projection'] is not None]))
    (OUT/'RESPONSES.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
