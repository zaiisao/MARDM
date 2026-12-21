"""Reweight fixed read-only probes after train-only coefficient calibration."""
import json
from pathlib import Path
OUT=Path(__file__).resolve().parent
def main():
    coef=json.loads((OUT/'calibration.json').read_text())['coefficient']
    for p in (OUT/'results/landscapes').glob('*.json'):
        rows=json.loads(p.read_text())
        for r in rows:r['combined']=r['reconstruction']+coef*r['physical']
        p.write_text(json.dumps(rows,allow_nan=False)+'\n')
    for p in (OUT/'results/directions').glob('*.json'):
        r=json.loads(p.read_text());r['coefficient']=coef
        a=r['terms']['reconstruction']['negative_gradient_movement']
        b=r['terms']['physical']['negative_gradient_movement']
        r['combined_negative_gradient_movement']={k:a[k]+coef*b[k] for k in a}
        p.write_text(json.dumps(r,allow_nan=False)+'\n')
if __name__=='__main__':main()
