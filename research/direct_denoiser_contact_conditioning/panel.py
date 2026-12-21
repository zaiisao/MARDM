"""Fix source-disjoint confirmation panel before examining new outcomes."""
from research.direct_denoiser_contact_conditioning.prepare import *
from research.full_dataset_contact_diffusion_recovery.evaluate import caption_for,PAT
import re
def main():
    tr=torch.load(CACHE/'train_data.pt',weights_only=False);va=torch.load(CACHE/'val_data.pt',weights_only=False)
    history=json.loads(SPLITS.read_text())['splits']
    excluded={str(r['source_id']).removeprefix('M') for rows in history.values() for r in rows}
    old=json.loads((ROOT/'research/full_dataset_contact_diffusion_recovery/TRAINING_CONFIG.json').read_text())
    excluded.update(str(x).removeprefix('M') for x in old.get('validation_sources',[]))
    excluded.update(str(m['src']).removeprefix('M') for m in tr['motions'])
    prev=ROOT/'research/full_dataset_contact_diffusion_recovery/eval_panel_18.json'
    if prev.exists():excluded.update(str(r['source']).removeprefix('M') for r in json.loads(prev.read_text()))
    rng=np.random.default_rng(2026122103)
    pool=[x for x in entries(va) if 32<=x[3]-x[2]<=196 and str(va['motions'][x[0]]['src']).removeprefix('M') not in excluded]
    rng.shuffle(pool)
    labeled=[(x,caption_for(va,x)) for x in pool]
    chosen=[];used=set()
    for pattern in PAT:
        num=0
        for item,cap in labeled:
            src=str(va['motions'][item[0]]['src']).removeprefix('M')
            if src not in used and re.search(pattern,cap,re.I):
                chosen.append(dict(entry=item,source=src,caption=cap));used.add(src);num+=1
                if num==8:break
    for item,cap in labeled:
        if len(chosen)>=48:break
        src=str(va['motions'][item[0]]['src']).removeprefix('M')
        if src not in used:chosen.append(dict(entry=item,source=src,caption=cap));used.add(src)
    dump(HERE/'panel_manifest.json',dict(seed=2026122103,selection='8 per caption category where available; fill to 48, source-disjoint from historical splits, native training and prior evaluation',rows=chosen))
    print('confirmation sources',len(chosen))
if __name__=='__main__':main()
