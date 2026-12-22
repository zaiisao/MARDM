"""Source-paired summaries of the fixed held-out native VLB evaluation."""
import argparse,json
from pathlib import Path
from research.correlated_sticking.summarize import paired

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    raw=json.loads(a.input.read_text())
    data={k:[dict(r,mode='correct') for r in v] for k,v in raw.items()}
    result={}
    for kind in ('raw','ema'):
        result[kind]={name:paired(data['initial_raw' if name=='initial' else name+'_'+kind],
           data['empirical_'+kind],('vlb','native_mse')) for name in ('initial','reconstruction','original','previous')}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
