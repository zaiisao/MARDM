from common import *
def main():
 dest=HERE/'manifests/physical_confirmation_S.json'
 if dest.exists():return
 train={baseline.canonical(x) for x in (DATA/'train.txt').read_text().split()}
 val={baseline.canonical(x) for x in (DATA/'val.txt').read_text().split()}
 old={r['source_id'] for r in read(ROOT/'research/component_validation_pipeline/manifests/panel_manifest.json')['confirmation']}
 ids=[x for x in (DATA/'test.txt').read_text().split() if not x.startswith('M') and x not in train|val|old and
  (DATA/'new_joint_vecs'/f'{x}.npy').exists() and (DATA/'texts'/f'{x}.txt').exists()]
 ids=sorted(set(ids),key=lambda x:hashlib.sha256(('repair-v1|'+x).encode()).hexdigest())[:5000]
 rows=[]
 for x in ids:
  n=min(196,len(np.load(DATA/'new_joint_vecs'/f'{x}.npy',mmap_mode='r'))//4*4)
  lines=(DATA/'texts'/f'{x}.txt').read_text().splitlines()
  cap=next((s.split('#')[0] for s in lines if s.endswith('#0.0#0.0')),lines[0].split('#')[0])
  if n>=40:rows.append(dict(id=x,source_id=x,frames=n,start=0,caption=cap))
 used={r['source_id'] for v in read(HERE/'manifests/splits.json')['splits'].values() for r in v}
 for name in ('D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R'):used|={r['source_id'] for r in read(HERE/f'manifests/physical_confirmation_{name}.json')['rows']}
 rr=rows[1376:1440];assert len(rr)==64 and not used&{r['source_id'] for r in rr}
 dump(dest,dict(rows=rr,selection='Next 64 canonical hash-ranked test sources after R',test_sha256=sha(DATA/'test.txt')))
 print('reserved',len(rr))
if __name__=='__main__':main()
