"""Estimate training-schedule contact occupancy from a fixed systematic sample."""
import json
import numpy as np
import torch
from research.full_dataset_contact_diffusion_recovery.common import *
from research.full_dataset_contact_diffusion_recovery.train import schedule
torch.set_num_threads(2);seed()
tr,va,emb,teacher,dep,ae,mu,sd=load_frozen('cuda:0')
adapter=Adapter(tr,emb,teacher,ae,mu,sd,'cuda:0')
batches=[]
for epoch in range(3):
    for items in schedule(tr,epoch,16):
        if len(batches)==10000:break
        batches.append(items)
    if len(batches)==10000:break
idx=np.linspace(0,len(batches)-1,64,dtype=int)
counts=np.zeros(7,dtype=np.int64);n=0
for step in idx:
    _,l,_,_,st,_,lens=adapter.batch(batches[step],seed_value=3407+int(step),crop=True)
    for j,L in enumerate(lens.tolist()):
        counts+=np.bincount(st[j,:,:L].cpu().numpy().reshape(-1),minlength=7)
    n+=len(l)
(OUT/'CONTACT_COVERAGE.json').write_text(json.dumps(dict(
    method='Independent frozen FFBS draws on 64 evenly spaced training batches; estimates coverage, not exact original cached draws.',
    zero_based_steps=idx.tolist(),examples=n,foot_frames=int(counts.sum()),
    counts=counts.tolist(),fractions=(counts/counts.sum()).tolist()),indent=2)+'\n')
