"""Freeze disjoint splits before fitting. No metric-based selection."""
from common import *
def main():
 p=HERE/'manifests/splits.json'
 if p.exists():return
 train={baseline.canonical(x) for x in (DATA/'train.txt').read_text().split()}
 val={baseline.canonical(x) for x in (DATA/'val.txt').read_text().split()}
 old={r['source_id'] for r in read(ROOT/'research/component_validation_pipeline/manifests/panel_manifest.json')['confirmation']}
 def candidates(split,excluded):
  ids=(DATA/(split+'.txt')).read_text().split()
  ids=[x for x in ids if not x.startswith('M') and x not in excluded and (DATA/'new_joint_vecs'/f'{x}.npy').exists() and (DATA/'texts'/f'{x}.txt').exists()]
  return sorted(set(ids),key=lambda x:hashlib.sha256(('repair-v1|'+x).encode()).hexdigest())
 tr=candidates('train',set());va=candidates('val',train|old);te=candidates('test',train|val|old)
 def rows(ids):
  out=[]
  for x in ids:
   n=min(196,len(np.load(DATA/'new_joint_vecs'/f'{x}.npy',mmap_mode='r'))//4*4)
   lines=(DATA/'texts'/f'{x}.txt').read_text().splitlines()
   cap=next((s.split('#')[0] for s in lines if s.endswith('#0.0#0.0')),lines[0].split('#')[0])
   if n>=40:out.append(dict(id=x,source_id=x,frames=n,start=0,caption=cap))
  return out
 tr,va,te=rows(tr[:2200]),rows(va[:300]),rows(te[:500])
 assert len(tr)>=2048 and len(va)>=128 and len(te)>=384
 splits=dict(train=tr[:2048],development=va[:128],confirmation_A=te[:128],
  confirmation_B=te[128:256],confirmation_C=te[256:384])
 ids=[{r['source_id'] for r in v} for v in splits.values()]
 assert sum(map(len,ids))==len(set.union(*ids))
 dump(p,dict(splits=splits,selection='SHA256 rank of canonical unmirrored IDs; first valid clips, no performance selection',
  split_hashes={s:sha(DATA/(s+'.txt')) for s in ('train','val','test')},
  prior_panel_excluded=True,confirmation_policy='A geometry, B contact prior, C generator; no training or selection on confirmation.'))
 print('reserved', {k:len(v) for k,v in splits.items()},flush=True)
if __name__=='__main__':main()
