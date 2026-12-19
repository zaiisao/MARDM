"""Verify fixed-plan occupancy and server-side video integrity."""
import json,subprocess,shutil
from pathlib import Path
import numpy as np
from vg_common import OUT,sha
D=Path(__file__).resolve().parent/'results'
def main():
 root=Path(OUT);plans=np.load(root/'evaluation_plans.npz')
 keys={'recorded':'recorded_states','text':'text_states','manual':'manual_states',
       'manual_shifted':'manual_shifted_states'}
 n=0;bad=[]
 for arm in ('P0','A','B','C','D'):
  for path in (root/'evaluation'/arm).glob('*.jsonl'):
   for i,line in enumerate(path.read_text().splitlines()):
    r=json.loads(line);s=plans[keys[r['condition']]][i,:,:r['frames']]
    occ=np.bincount(s.ravel(),minlength=7)/s.size
    if np.max(np.abs(occ-r['metrics']['occupancy']))>1e-6:bad.append([arm,path.name,i])
    n+=1
 assert n==3024 and not bad,(n,bad[:5])
 videos=[]
 for path in sorted((root/'videos').glob('*.mp4')):
  info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_format','-show_streams',
                                         '-of','json',str(path)],text=True))
  videos.append(dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,
    duration_s=float(info['format']['duration']),codec=info['streams'][0]['codec_name']))
 assert len(videos)==9,len(videos)
 (D/'verification.json').write_text(json.dumps(dict(plan_occupancy_matches=n,
   video_files=videos,plan_sha256=sha(root/'evaluation_plans.npz')),indent=2)+'\n')
 shutil.copy(root/'evaluation_plans.npz',D/'evaluation_plans.npz')
 shutil.copy(root/'evaluation_plan_hashes.json',D/'evaluation_plan_hashes.json')
 print(n,'plan matches and',len(videos),'valid videos')
if __name__=='__main__':main()
