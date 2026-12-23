"""Inventory completed final checkpoints and compact reproducibility metadata."""
import json,hashlib,shutil
from pathlib import Path
import numpy as np
from common import arm_dir,BASE
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 out=Path(__file__).parent/'results/provenance';out.mkdir(exist_ok=False)
 records=[];configs=[]
 for arm in ['native','cawd','motion67']:
  d=arm_dir(arm);cfg=json.loads((d/'config.json').read_text());configs.append(cfg)
  for name in ['config.json','normalizer.npz','train.jsonl']:
   with (d/name).open('rb') as src,(out/(arm+'_'+name)).open('xb') as dst:shutil.copyfileobj(src,dst)
  for name in ['config.json','normalizer.npz','stream.npz','train.jsonl']+[f'ae_step{s:05d}.pt' for s in [1000,2000,5000,10000]]:
   f=d/name;records.append(dict(arm=arm,file=name,path=str(f),bytes=f.stat().st_size,sha256=sha(f)))
 assert len({c['init_sha256'] for c in configs})==1
 assert len({c['stream_sha256'] for c in configs})==1
 result=dict(configs=configs,artifacts=records,native_statistics=json.loads((BASE/'native_trainonly/manifest.json').read_text()))
 with (out/'manifest.json').open('x') as f:json.dump(result,f,indent=2)
 print('Verified',len(records),'files')
if __name__=='__main__':main()
