"""Copy completed matched-run artifacts to durable storage; never overwrite files."""
import json,hashlib,shutil,zipfile
from pathlib import Path
from common import BASE,SOURCE
SOURCE=Path('/home/sogang/.tmp/motion67-ae/research/motion67_ae/results')
DEST=BASE/'matched_archive'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 DEST.mkdir(exist_ok=True)
 records=[]
 for arm in ['native','cawd','motion67']:
  d=DEST/arm;d.mkdir(exist_ok=True)
  src=SOURCE/arm
  files=['config.json','normalizer.npz','stream.npz']+[f'ae_step{s:05d}.pt' for s in [1000,2000,5000,10000]]
  if (src/'train.jsonl').exists():
   lines=(src/'train.jsonl').read_text().splitlines()
   if lines and json.loads(lines[-1])['step']==10000:files+=['train.jsonl']
  for name in files:
   f=src/name
   if not f.exists():continue
   if name.endswith(('.pt','.npz')) and not zipfile.is_zipfile(f):continue
   target=d/name
   if not target.exists():
    with f.open('rb') as i,target.open('xb') as o:shutil.copyfileobj(i,o)
   records.append(dict(arm=arm,file=name,path=str(target),bytes=target.stat().st_size,sha256=digest(target)))
 n=next(i for i in range(1000) if not (DEST/f'manifest_{i:03d}.json').exists())
 with (DEST/f'manifest_{n:03d}.json').open('x') as f:json.dump(records,f,indent=2)
 print(DEST/f'manifest_{n:03d}.json')
if __name__=='__main__':main()
