"""Render four-arm intrinsic generation panels with matched fixed camera and timing."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
BONES=[(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),
       (9,12),(12,15),(9,13),(13,16),(16,18),(18,20),(9,14),(14,17),(17,19),(19,21)]
ARMS=['control','c_0.0001','c_0.001','c_0.01']
COLORS={'control':'#38536f','c_0.0001':'#487c77','c_0.001':'#bd8734','c_0.01':'#9c4d58'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--step',type=int,required=True);p.add_argument('--panel',default='historical8');p.add_argument('--indices',type=int,nargs='+',default=[1,2,3,4]);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 arrays={arm:np.load(a.root/arm/f'generated_{a.panel}_{a.step:04d}.npz') for arm in ARMS}
 for idx in a.indices:
  ws={arm:arrays[arm]['world'][idx,:int(arrays[arm]['lengths'][idx])] for arm in ARMS}
  n=min(map(len,ws.values())); allw=np.concatenate([w[:n] for w in ws.values()]); xx=.87*allw[...,0]+.5*allw[...,2]
  lo,hi=float(xx.min())-.25,float(xx.max())+.25; ymax=max(1.8,float(allw[...,1].max())+.2)
  feet_all=np.concatenate([w[:n,[7,8,10,11]] for w in ws.values()]); feet_proj=.87*feet_all[...,0]+.5*feet_all[...,2]
  flo,fhi=float(feet_proj.min())-.08,float(feet_proj.max())+.08; fylo=float(feet_all[...,1].min())-.03; fyhi=float(feet_all[...,1].max())+.08
  fscale=min(360/max(fhi-flo,.1),260/max(fyhi-fylo,.15))
  scale=min(360/max(hi-lo,.1),260/ymax); full=[]; close=[]
  for t in range(0,n,2):
   im=Image.new('RGB',(4*400,340),'#f4f5f7');draw=ImageDraw.Draw(im)
   ci=Image.new('RGB',(4*400,340),'#f4f5f7');dc=ImageDraw.Draw(ci)
   for j,arm in enumerate(ARMS):
    w=ws[arm][:n];x0=j*400;draw.text((x0+10,8),arm,fill='#202632')
    px=x0+20+(.87*w[t,:,0]+.5*w[t,:,2]-lo)*scale;py=315-w[t,:,1]*scale
    draw.line((x0+8,315,x0+392,315),fill='#818894',width=2)
    for u,v in BONES:draw.line((px[u],py[u],px[v],py[v]),fill=COLORS[arm],width=4)
    for k in (7,8,10,11):draw.ellipse((px[k]-4,py[k]-4,px[k]+4,py[k]+4),fill='#dc7b29')
    # Close view uses identical scale/camera for all four, centered on the shared feet envelope.
    feet=w[t,[7,8,10,11]]; fx=.87*feet[:,0]+.5*feet[:,2]; fy=feet[:,1]
    feet_x=x0+20+(fx-flo)*fscale
    feet_y=315-(fy-fylo)*fscale
    dc.text((x0+10,8),arm+' feet',fill='#202632');dc.line((x0+8,315,x0+392,315),fill='#818894',width=2)
    for q,(u,v) in enumerate(((0,2),(1,3))):
     dc.line((feet_x[u],feet_y[u],feet_x[v],feet_y[v]),fill=COLORS[arm],width=7)
     for k in (u,v):dc.ellipse((feet_x[k]-6,feet_y[k]-6,feet_x[k]+6,feet_y[k]+6),fill='#dc7b29')
   full.append(im);close.append(ci)
  name=f'{a.panel}_step{a.step:04d}_prompt{idx:02d}'
  full[0].save(a.out/f'{name}_full.gif',save_all=True,append_images=full[1:],duration=100,loop=0,optimize=False)
  close[0].save(a.out/f'{name}_feet.gif',save_all=True,append_images=close[1:],duration=100,loop=0,optimize=False)
 print('rendered',len(a.indices),'full and foot views at identical 10 fps')
if __name__=='__main__':main()
