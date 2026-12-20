"""Reserve unseen canonical test sources for the physical readout confirmation."""
from common import *
def main():
 dest=HERE/'manifests/physical_confirmation_D.json'
 if dest.exists():return
 train={baseline.canonical(x) for x in (DATA/'train.txt').read_text().split()}
 val={baseline.canonical(x) for x in (DATA/'val.txt').read_text().split()}
 old={r['source_id'] for r in read(ROOT/'research/component_validation_pipeline/manifests/panel_manifest.json')['confirmation']}
 ids=[x for x in (DATA/'test.txt').read_text().split() if not x.startswith('M') and x not in train|val|old and
  (DATA/'new_joint_vecs'/f'{x}.npy').exists() and (DATA/'texts'/f'{x}.txt').exists()]
 ids=sorted(set(ids),key=lambda x:hashlib.sha256(('repair-v1|'+x).encode()).hexdigest())[:500]
 rows=[]
 for x in ids:
  n=min(196,len(np.load(DATA/'new_joint_vecs'/f'{x}.npy',mmap_mode='r'))//4*4)
  lines=(DATA/'texts'/f'{x}.txt').read_text().splitlines()
  cap=next((s.split('#')[0] for s in lines if s.endswith('#0.0#0.0')),lines[0].split('#')[0])
  if n>=40:rows.append(dict(id=x,source_id=x,frames=n,start=0,caption=cap))
 previous=read(HERE/'manifests/splits.json')['splits']
 used={r['source_id'] for v in previous.values() for r in v}
 assert not ({r['source_id'] for r in rows[:448]} & train)
 assert all(r['source_id'] not in used for r in rows[384:448])
 assert [r['source_id'] for r in rows[256:384]]==[r['source_id'] for r in previous['confirmation_C']]
 dump(dest,dict(rows=rows[384:448],selection='Next 64 canonical unmirrored test sources after C, hash-ranked before results',
  excluded='Training, validation, historical panel and existing repair splits',test_sha256=sha(DATA/'test.txt')))
 print('reserved',len(rows[384:448]))
if __name__=='__main__':main()
