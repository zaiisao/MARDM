"""Deterministically selected synchronized reference/P0/J3 native-motion videos."""
import sys,subprocess,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from PIL import Image,ImageDraw
from models.foot_contact.inference import recover_world_joints
from models.foot_contact.geometry import support_point_positions
from utils.motion_process import t2m_kinematic_chain

def get_motion(folder,index):
 for p in sorted(folder.glob('batch_*.npz')):
  a=dict(np.load(p));where=np.flatnonzero(a['indices']==index)
  if len(where):return torch.tensor(a['motion'][where[0]])
 raise KeyError(index)
def main(contrasts=False):
 torch.set_num_threads(2)
 z=dict(np.load(STORE/'plans_24.npz'));rows=panel(24);m=torch.tensor(z['mean']);sd=torch.tensor(z['std'])
 out=STORE/('videos_contrasts' if contrasts else 'videos');out.mkdir(exist_ok=True);index=[]
 if contrasts:
  scores=[]
  for batch in sorted((STORE/'gen_24_P0_correct_cfg1_d0').glob('batch_*.npz')):
   with np.load(batch) as a:
    scores.extend(dict(source=int(i),**r) for i,r in zip(a['indices'],json.loads(str(a['movement']))))
  eligible=sorted((r['stick_cm_s'],r['source']) for r in scores if r.get('stick_cm_s') is not None)
  picks=[('lower_stick_speed',eligible[round((len(eligible)-1)*.1)][1]),
         ('higher_stick_speed',eligible[round((len(eligible)-1)*.9)][1])]
  selection='P0 CFG1 diagnostic panel, 10th/90th percentile prescribed sticking speed; excludes missing targets'
 else:
  picks=[(cat,next(j for j,r in enumerate(rows) if r['category']==cat)) for cat in ('standing','walking','running','jumping','sliding')]
  selection='first preselected diagnostic source in category'
 for cat,i in picks:
  n=int(z['lengths'][i])
  xs=[torch.tensor(z['x'][i])]
  for model in ('P0','J3'):
   xs.append(get_motion(STORE/f'gen_24_{model}_correct_cfg1_d0',i))
  g=torch.tensor(z['geometry'][i]);s=z['states'][i,:,:n];joints=[];heights=[]
  for x in xs:
   j=recover_world_joints(x[None],torch.tensor([n]),m,sd)[0,:n]
   a=j[:,[7,8]].permute(1,0,2);t=j[:,[10,11]].permute(1,0,2)
   pts=support_point_positions(a,t,g)
   joints.append(j.numpy());heights.append(pts[...,1].min(-1).values.numpy())
  dest=out/f'{cat}_{rows[i]["id"]}.mp4';W,H=1080,600
  proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24',
    '-s',f'{W}x{H}','-r','20','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','22',str(dest)],stdin=subprocess.PIPE)
  colors=['#ed785a','#4ca9f7','#80c783','#e4bc54','#b68ad9','#71ceba','#eb85ae']
  # Stable orthographic camera, root-relative horizontal position, fixed vertical scale.
  for frame in range(n):
   im=Image.new('RGB',(W,H),'#141b24');d=ImageDraw.Draw(im)
   for col,(j,h,title) in enumerate(zip(joints,heights,('Recorded','P0','J3'))):
    x0=col*360
    d.text((x0+10,8),f'{title} | {cat} | frame {frame+1}/{n}',fill='white')
    p=j[frame];root=p[0];scale=155
    def project(v):
     dx,dz=v[0]-root[0],v[2]-root[2]
     return (int(x0+180+scale*(.87*dx+.5*dz)),int(310-scale*v[1]))
    d.line((x0+8,310,x0+352,310),fill='#607080',width=2)
    for chain in t2m_kinematic_chain:
     for a,b in zip(chain[:-1],chain[1:]):
      d.line((*project(p[a]),*project(p[b])),fill='#b9d2e7',width=3)
    for side,foot in enumerate((10,11)):
     xx,yy=project(p[foot]);d.ellipse((xx-4,yy-4,xx+4,yy+4),fill=('#ff916e','#62b3ff')[side])
    d.text((x0+10,322),f'Foot heights m: {h[0,frame]:+.2f}  {h[1,frame]:+.2f}',fill='white')
    d.text((x0+10,340),'Supplied states L / R',fill='#9eb2c5')
    for side in range(2):
     yy=359+side*15
     for k in range(n):
      xx=x0+22+int(k*325/n);xn=x0+22+int((k+1)*325/n)
      d.rectangle((xx,yy,xn,yy+11),fill=colors[int(s[side,k])])
     cur=x0+22+int(frame*325/n);d.line((cur,yy-2,cur,yy+13),fill='white',width=2)
    d.text((x0+10,402),'0 air  1 flat stick  2 flat slide',fill='#9eb2c5')
    d.text((x0+10,417),'3/4 forefoot  5/6 toe',fill='#9eb2c5')
    d.text((x0+10,451),'Foot close-ups | left / right',fill='#9eb2c5')
    for side,(ank,toe) in enumerate(((7,10),(8,11))):
     mid=x0+90+side*180;aa=p[ank];tt=p[toe]
     def footproject(v):
      return (int(mid+500*(.87*(v[0]-aa[0])+.5*(v[2]-aa[2]))),int(568-500*v[1]))
     d.line((mid-80,568,mid+80,568),fill='#607080',width=2)
     d.line((*footproject(aa),*footproject(tt)),fill=('#ff916e','#62b3ff')[side],width=5)
     for v in (aa,tt):
      xx,yy=footproject(v);d.ellipse((xx-3,yy-3,xx+3,yy+3),fill='white')
     d.text((mid-70,581),f'state {int(s[side,frame])}  h {h[side,frame]:+.2f}m',fill='white')
    if col:d.line((x0,0,x0,H),fill='#485461',width=2)
   d.text((10,430),'Root-following view | fixed geometry and supplied plan | 20 Hz | no correction',fill='#9eb2c5')
   proc.stdin.write(im.tobytes())
  proc.stdin.close()
  if proc.wait()!=0:raise RuntimeError('ffmpeg failed')
  index.append(dict(category=cat,source=rows[i]['source_id'],selection=selection,
    path=str(dest),sha256=sha(dest),frames=n,models=['recorded','P0','J3'],cfg=1,draw=0))
 dump(HERE/'video_index'/('contrasts.json' if contrasts else 'index.json'),index)
 dump(out/'complete.json',dict(status='complete',index=index))
 print('videos complete',flush=True)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--contrasts',action='store_true');main(ap.parse_args().contrasts)
