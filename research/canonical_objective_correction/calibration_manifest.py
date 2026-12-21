"""Describe source-level action coverage of the already selected training batches."""
import json,re,hashlib
from pathlib import Path
import torch
from research.physics_ready_contract.calibrate import CACHE
from research.physics_ready_contract.historical_sampling import schedule

OUT=Path(__file__).resolve().parent
PATTERNS={
 'standing':r'\b(stand|stands|standing|stood|still)\b',
 'walking':r'\b(walk|walks|walking|stroll)\b',
 'running':r'\b(run|runs|running|jog|jogging|sprint)\b',
 'jumping':r'\b(jump|jumps|jumping|hop|hops|hopping|leap)\b',
 'dancing':r'\b(dance|dances|dancing)\b',
 'sliding':r'\b(slide|slides|sliding|shuffle|shuffling)\b'
}
def main():
    ds=torch.load(CACHE/'train_data.pt',map_location='cpu',weights_only=False)
    batches=schedule(ds,2,16)
    cal=json.loads((OUT/'calibration.json').read_text())
    rows=[]
    for r in cal['rows']:
        sources=[]
        for i,c,a,b in batches[r['batch_index']]:
            mid=ds['motions'][i]['mid']
            file=Path('/disk4/jaehoon/HumanML3D/texts')/(mid.removeprefix('M')+'.txt')
            txt=file.read_text().lower() if file.exists() else ''
            labels=[k for k,p in PATTERNS.items() if re.search(p,txt)]
            sources.append(dict(source=ds['motions'][i]['src'],motion=mid,caption_index=c,
                                crop=[a,b],source_caption_categories=labels))
        rows.append(dict(batch_index=r['batch_index'],sources=sources))
    (OUT/'calibration_manifest.json').write_text(json.dumps(dict(
        note='Keyword matches over source caption files, not guaranteed to identify the selected caption.',
        batches=rows),indent=2)+'\n')
if __name__=='__main__':main()
