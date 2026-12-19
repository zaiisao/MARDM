"""Matched source physical distribution screens for both native checkpoints."""
from common import *
from physical import NAMES
from synthesize import describe

def load_obs(pattern):
 return np.concatenate([np.load(f)['observations'] for f in sorted(pattern)])

def main():
 out={}
 for model in ('P0','J3'):
  folder=STORE/f'gen_24_{model}_correct_cfg1_d0_trace'
  files=sorted(folder.glob('batch_*.npz'));zs=[dict(np.load(f)) for f in files]
  names=list(zs[0]['trace_names']);index=names.index('mar8_t25_xstart')
  reverse=np.concatenate([z[f'trace_{index}'] for z in zs])
  ids=np.unique(reverse[:,0])
  levels={'recorded':load_obs([STORE/'recorded_24.npz']),
          'ae':load_obs([STORE/'ae_24.npz']),
          'teacher_t25':load_obs(STORE.glob(f'teacher_{model}_t25_*.npz')),
          'reverse_clean':reverse,'final':np.concatenate([z['observations'] for z in zs])}
  out[model]={'source_count':len(ids),'sources':ids.astype(int).tolist(),'levels':{}}
  for stage,a in levels.items():
   a=a[np.isin(a[:,0],ids)];out[model]['levels'][stage]={}
   for code,name in enumerate(NAMES):
    sub=a[a[:,1]==code]
    if not len(sub):continue
    stat,_=describe(sub,code)
    out[model]['levels'][stage][name]=stat
 dump(HERE/'results'/'physical_trace_matched.json',out)
 dump(STORE/'trace_screens_complete.json',dict(models=list(out)))
 print('matched trace screens complete',flush=True)
if __name__=='__main__':main()
