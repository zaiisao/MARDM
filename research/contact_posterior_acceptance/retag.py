"""Apply the stricter caption-only support tag to already computed cases."""
import json,gzip
from pathlib import Path
from research.fixed_geometry_contact.train_and_eval_abc import DATA_ROOT
from research.contact_posterior_acceptance.extra_panel import tags
ROOT=Path(__file__).parent
for out in (ROOT,ROOT/'expanded'):
    panel=json.loads((out/'panel.json').read_text())
    if out==ROOT:
        caps=[(DATA_ROOT/'texts'/f'{mid}.txt').read_text().splitlines()[0].split('#')[0].strip() for mid in panel['ids']]
    else:caps=json.loads((out/'selection.json').read_text())['captions']
    panel['categories']=[tags(cap) for cap in caps]
    (out/'panel.json').write_text(json.dumps(panel,indent=2)+'\n')
    with gzip.open(out/'cases.json.gz','rt') as f:raw=json.load(f)
    for rows in raw.values():
        for row in rows:row['categories']=panel['categories'][row['index']//2]
    with gzip.open(out/'cases.json.gz','wt') as f:json.dump(raw,f,separators=(',',':'),allow_nan=False)
