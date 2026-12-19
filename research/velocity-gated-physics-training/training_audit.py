"""Verify matched streams, update counts and saved checkpoint provenance."""
import argparse,json
from pathlib import Path
import numpy as np
import torch,hashlib
from vg_common import OUT,sha

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default=OUT);a=p.parse_args();root=Path(a.root)
 logs={};summary={};manifest={};initial={}
 for arm in ('A','B','C','D'):
  d=root/arm
  rows=[json.loads(l) for l in (d/'training.jsonl').read_text().splitlines()]
  assert [r['step'] for r in rows]==list(range(1,1001))
  assert json.loads((d/'completion.json').read_text())['successful_updates']==1000
  logs[arm]=[r['stream_sha256'] for r in rows]
  summary[arm]={k:dict(mean=float(np.mean([r[k] for r in rows])),
       last100=float(np.mean([r[k] for r in rows[-100:]]))) for k in
       ('A','B','total','gradient_norm','optimizer_update_l2')}
  summary[arm]['occupancy_mean']=np.mean([r['occupancy'] for r in rows],axis=0).tolist()
  summary[arm]['components_last100']={k:float(np.mean([r['components'][k] for r in rows[-100:]]))
      for k in rows[-1]['components']}
  cp=torch.load(d/'step_0000.pt',map_location='cpu',weights_only=False)
  h=hashlib.sha256()
  for name,t in sorted(cp['raw'].items()):
   h.update(name.encode());h.update(t.contiguous().numpy().tobytes())
  initial[arm]=h.hexdigest()
  del cp
  manifest[arm]={}
  for step in (0,100,300,500,1000):
   path=d/f'step_{step:04d}.pt'
   manifest[arm][str(step)]=dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))
 matches={a:sum(x==y for x,y in zip(logs['A'],v)) for a,v in logs.items()}
 assert all(n==1000 for n in matches.values()),matches
 assert len(set(initial.values()))==1,initial
 result=dict(stream_hash_matches_vs_A=matches,initial_parameter_sha256=initial,training_seed_count=1,summary=summary,checkpoints=manifest)
 (root/'training_audit.json').write_text(json.dumps(result,indent=2)+'\n')
 print(matches)
if __name__=='__main__':main()
