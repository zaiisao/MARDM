"""Paired source-level comparisons of the four saved update-25 arms."""
import json
import re
from pathlib import Path
from .reconstruction_control import derived_nll
from research.upstream_aligned_continuation.run import PANEL, read, compare

def main():
    here=Path(__file__).resolve().parent
    control=here/'reconstruction_control_results'
    upstream=here.parent/'upstream_aligned_continuation'
    derived=here/'results'
    moving={r['source'] for r in json.loads(PANEL.read_text())['rows']
            if re.search(r'walk|run|jog|jump|hop|slide|shuffle|dance|stroll|turn',r['caption'],re.I)}
    baseline=read(control/'00000_raw.json.gz')
    result={}
    for kind in ('raw','ema'):
        arms={
            'native_mse':upstream/'reconstruction_control/results'/f'00025_{kind}.json.gz',
            'native_mse_physics':upstream/'results'/f'00025_{kind}.json.gz',
            'derived_nll_physics':derived/f'00025_{kind}.json.gz',
            'derived_nll_only':control/f'00025_{kind}.json.gz'}
        rows={name:read(path) for name,path in arms.items()}
        result[kind]=dict(against_initial={name:dict(all=compare(baseline,r),moving=compare(baseline,r,moving))
            for name,r in rows.items()},derived_only_vs_others={
            name:dict(all=compare(r,rows['derived_nll_only']),moving=compare(r,rows['derived_nll_only'],moving))
            for name,r in rows.items() if name!='derived_nll_only'})
    (control/'four_arm_paired_25.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
