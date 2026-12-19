"""Freeze source-selected panels and checkpoint identities before diagnostics."""
import json,re,hashlib,subprocess
from collections import defaultdict
from common import *

def main():
 train={canonical(x) for x in (DATA/'train.txt').read_text().split()}
 val=(DATA/'val.txt').read_text().split()
 hist=json.loads((ROOT/'research/historical-physical-evaluation/dev_panel_256.json').read_text())['items']
 candidates={}
 for row in hist:
  name=row['motion_id'];cat={'stationary':'standing'}.get(row['category'],row['category'])
  candidates[name]=(cat,row['caption'])
 patterns={'sliding':r'\b(slid(?:e|es|ing)|shuffl\w*|skating)\b',
  'unilateral':r'\b(one (?:leg|foot)|(?:left|right) (?:leg|foot) only|single.leg)\b',
  'stairs':r'\b(stairs?|steps? (?:up|down)|staircase|stairway)\b'}
 for name in val:
  p=DATA/'texts'/(name+'.txt')
  if not p.exists():continue
  caps=[s.split('#')[0] for s in p.read_text().splitlines() if s.endswith('#0.0#0.0')]
  for cat,pat in patterns.items():
   match=next((c for c in caps if re.search(pat,c,re.I)),None)
   if match:candidates[name]=(cat,match);break
 groups=defaultdict(list);seen=set()
 cats=json.loads((HERE/'protocol.json').read_text())['strata']
 for name,(cat,cap) in candidates.items():
  key=canonical(name);p=DATA/'new_joint_vecs'/(name+'.npy')
  if cat not in cats or key in train or not p.exists() or key in seen:continue
  n=min(196,len(np.load(p,mmap_mode='r'))//4*4)
  if n<40:continue
  seen.add(key);groups[cat].append(dict(id=name,source_id=key,category=cat,caption=cap,frames=n,start=0))
 for cat in cats:groups[cat].sort(key=lambda r:hashlib.sha256(('cv-v1|'+r['source_id']).encode()).hexdigest())
 if any(len(groups[c])<3 for c in cats):raise RuntimeError({c:len(groups[c]) for c in cats})
 diag=[r for c in cats for r in groups[c][:3]]
 conf=[r for c in cats for r in groups[c][:8]]
 assert len({r['source_id'] for r in conf})==len(conf)
 dump(HERE/'manifests/panel_manifest.json',dict(diagnostic=diag,confirmation=conf,
   counts={c:len(groups[c]) for c in cats},train_overlap=0,train_sha256=sha(DATA/'train.txt'),
   val_sha256=sha(DATA/'val.txt'),selection='hash rank within strata; raw full clip truncated to 196 and multiple of 4'))
 cp={k:dict(path=v,sha256=sha(v),bytes=Path(v).stat().st_size) for k,v in PATHS.items()}
 dump(HERE/'manifests/checkpoint_manifest.json',dict(checkpoints=cp,base_commit=json.loads((HERE/'protocol.json').read_text())['base_commit']))
 dump(HERE/'manifests/evaluation_protocol.json',json.loads((HERE/'protocol.json').read_text()))
 dump(HERE/'manifests/evidence_manifest.json',dict(coordinates='HumanML3D native 67D RIC, denormalize with train Mean/Std, 22 world joints, Y up, 20 Hz',
   geometry='6 ankle-to-toe and perpendicular-up offsets per foot in foot lengths',
   states='production seven states, temporal FFBS, fixed source paths for comparisons',
   masks='valid frames only, lengths multiples of 4',seed=SEED,
   source='HumanML3D validation; source-level train exclusion; historical 256 panel plus caption-selected special strata',
   independent_contact_truth=False))
 print('panel',len(diag),len(conf),{c:len(groups[c]) for c in cats},flush=True)
if __name__=='__main__':main()
