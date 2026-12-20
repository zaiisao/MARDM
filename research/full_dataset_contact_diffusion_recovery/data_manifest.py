"""Reconstruct the deterministic training schedule and report actual coverage."""
import json
from collections import Counter
import numpy as np
import torch
from research.full_dataset_contact_diffusion_recovery.common import CACHE,OUT,entries
from research.full_dataset_contact_diffusion_recovery.train import schedule
tr=torch.load(CACHE/'train_data.pt',map_location='cpu',weights_only=False)
va=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
allitems=entries(tr);seen=set();mids=set();sources=set();captions=set()
lengths=[];crops=set();step=epoch=0
while step<10000:
    for items in schedule(tr,epoch,16):
        rng=np.random.default_rng(3407+step)
        for i,c,a,b in items:
            if b-a>196:a+=int(rng.integers(0,b-a-196+1));b=a+196
            b=a+((b-a)//4)*4
            seen.add((i,c));mids.add(tr['motions'][i]['mid']);sources.add(tr['motions'][i]['src'])
            captions.add(c);lengths.append(b-a);crops.add((i,c,a,b))
        step+=1
        if step==10000:break
    epoch+=1
valsrc={x['src'] for x in va['motions']}
out=dict(updates=step,examples=len(lengths),unique_motion_entries=len({i for i,c in seen}),
    unique_motion_ids=len(mids),unique_source_ids=len(sources),unique_caption_indices=len(captions),
    unique_motion_caption_pairs=len(seen),unique_cropped_paths=len(crops),
    available_motion_entries=len(tr['motions']),available_caption_pairs=len(allitems),
    available_source_ids=len({m['src'] for m in tr['motions']}),
    effective_pair_passes=len(lengths)/len(allitems),source_overlap_with_validation=len(sources&valsrc),
    crop_length_frames_quantiles=dict(zip(('min','p10','p50','p90','max'),map(float,np.quantile(lengths,[0,.1,.5,.9,1])))),
    crop_length_frames_histogram={str(k):v for k,v in sorted(Counter(lengths).items())},
    contact_coverage='Frozen posterior; see upstream full-dataset frozen likelihood SUMMARY.json. Training path occupancy was not separately logged.')
(OUT/'DATA_COVERAGE.json').write_text(json.dumps(out,indent=2)+'\n')
