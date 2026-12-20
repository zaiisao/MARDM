"""Offline per-foot onset/release precision, recall and response from saved motions."""
import json,gzip
import numpy as np
import torch
from research.full_dataset_contact_diffusion_recovery.common import OUT
from research.full_dataset_contact_diffusion_recovery.figures import collect,residuals

def score(target,pred):
    totals={}
    for name,sign in [('onset',1),('release',-1)]:
        nr=npred=tp=0;errors=[]
        for a,b in zip(target,pred):
            r=np.flatnonzero(np.diff(a.astype(int))==sign)+1
            p=np.flatnonzero(np.diff(b.astype(int))==sign)+1
            nr+=len(r);npred+=len(p);ri=set();pi=set()
            for dist,i,j in sorted((abs(int(x-y)),i,j) for i,x in enumerate(r) for j,y in enumerate(p)):
                if dist>2 or i in ri or j in pi:continue
                ri.add(i);pi.add(j);tp+=1;errors.append(dist/20)
        totals[name]=dict(reference=nr,predicted=npred,matched=tp,
            precision=tp/npred if npred else None,recall=tp/nr if nr else None,
            matched_error_s=float(np.mean(errors)) if errors else None)
    return totals

def main():
    torch.set_num_threads(2)
    out={}
    tags=['00000_cfg1_n18','J3_cfg1_n18','01000_cfg1_n18','03000_cfg1_n18','05000_cfg1_n18',
          '10000_cfg1_n18','10000_cfg4.5_n18','10000_cfg1_n18_reversed','10000_cfg4.5_n18_reversed']
    for tag in tags:
        modes=['reversed'] if tag.endswith('_reversed') else (
            ['correct','shifted','shuffled','absent','prior','side_swapped'] if tag.startswith('10000') else ['correct'])
        for mode in modes:
            data=collect(tag,mode)
            if not data:continue
            rows={}
            for i,(w,g,s) in data.items():
                *_,ground=residuals(w,g,s)
                rows[str(i)]=score((s!=0).numpy(),ground.numpy())
            out[tag+'_'+mode]=rows
    with gzip.open(OUT/'event_details.json.gz','wt') as f:json.dump(out,f,separators=(',',':'))
if __name__=='__main__':main()
