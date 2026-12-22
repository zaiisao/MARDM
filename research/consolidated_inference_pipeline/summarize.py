"""Source-paired summaries for terminal correction."""
import argparse,json
from pathlib import Path
import numpy as np

def write_json(path,obj):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    files=sorted((a.run/'cases').glob('???_prior.json'))+sorted((a.run/'cases').glob('???_posterior.json'))
    rows=[json.loads(x.read_text()) for x in files]
    def stats(x,y):
        rng=np.random.default_rng(91019);n=len(x)
        ix=rng.integers(n,size=(10000,n));delta=y-x
        return dict(n=n,before=float(x.mean()),after=float(y.mean()),difference=float(delta.mean()),
            ci95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist())
    out={}
    for mode in ('prior','posterior'):
        out[mode]={}
        for subset in ('all','moving'):
            r=[v for v in rows if v['mode']==mode and (subset=='all' or v['moving'])]
            vals={}
            for k in r[0]['before'] if r else []:
                pairs=[(v['before'][k],v['after'][k]) for v in r
                    if v['before'][k] is not None and v['after'][k] is not None]
                if pairs:
                    x,y=np.array(pairs,dtype=float).T;vals[k]=stats(x,y)
            vals['accepted']=sum(v['correction']['alpha']>0 for v in r)
            vals['sources']=len(r)
            vals['mean_correction_seconds']=float(np.mean([v['correction_seconds'] for v in r])) if r else None
            vals['worsened_episode_sources']=sum(any(
                v['correction']['episodes_after'][k]['speed']>e['speed']+1e-6 or
                v['correction']['episodes_after'][k]['peak']>e['peak']+1e-6
                for k,e in v['correction']['episodes_before'].items()) for v in r)
            out[mode][subset]=vals
    response=[json.loads(x.read_text()) for x in sorted((a.run/'cases').glob('???_response.json'))]
    out['contact_response']={}
    for k in ('grounding','sliding'):
        v=[(r['before'][k],r['after'][k]) for r in response if r['before'][k] is not None and r['after'][k] is not None]
        if v:
            x,y=np.array(v).T;out['contact_response'][k]=stats(x,y)
    write_json(a.run/'summary.json',out)
if __name__=='__main__':main()
