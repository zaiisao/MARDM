"""Measure whether generated grounding changes follow supplied plan edits."""
import json,argparse
import numpy as np
import torch
from research.full_dataset_contact_diffusion_recovery.figures import collect,residuals,OUT

def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',default='10000_cfg1_n18');a=p.parse_args()
    torch.set_num_threads(2)
    correct=collect(a.tag,'correct');results={}
    for mode in ('shifted','shuffled','side_swapped','reversed'):
        alt=collect(a.tag+'_reversed' if mode=='reversed' else a.tag,mode);rows=[]
        for i in sorted(correct.keys()&alt.keys()):
            w,g,s=correct[i];v,gg,ss=alt[i]
            *_,p=residuals(w,g,s);*_,q=residuals(v,gg,ss)
            target=(ss!=0).float()-(s!=0).float()
            response=q.float()-p.float()
            den=float(target.square().sum())
            rows.append(dict(index=i,changed_frames=den,
                projection=None if den==0 else float((response*target).sum()/den),
                unchanged_region_change=float(response[target==0].abs().mean()) if (target==0).any() else None,
                foot_projection=[None if float(target[f].square().sum())==0 else float((response[f]*target[f]).sum()/target[f].square().sum()) for f in range(2)]))
        results[mode]=rows
    (OUT/f'responses_{a.tag}.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
