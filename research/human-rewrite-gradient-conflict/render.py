"""Render fixed camera skeleton comparisons from saved generated world joints."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
BONES=[(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),
       (9,12),(12,15),(9,13),(13,16),(16,18),(18,20),(9,14),(14,17),(17,19),(19,21)]
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--step',type=int,default=5000)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    arms=['control','c_0.0001','c_0.001','c_0.01']
    arms=[x for x in arms if (a.root/x/f'generated_{a.step:04d}.npz').exists()]
    arrays=[np.load(a.root/x/f'generated_{a.step:04d}.npz') for x in arms]
    for i in (0,1,4,5):
        worlds=[z['world'][i,:int(z['lengths'][i])] for z in arrays]
        allw=np.concatenate(worlds);px=.87*allw[...,0]+.5*allw[...,2]
        lo,hi=float(px.min())-.2,float(px.max())+.2
        scale=min(360/max(hi-lo,.1),260/max(float(allw[...,1].max())+.2,1.8))
        frames=[]
        for t in range(0,len(worlds[0]),2):
            im=Image.new('RGB',(400*len(arms),340),'#f4f5f7');d=ImageDraw.Draw(im)
            for j,w in enumerate(worlds):
                x=j*400;d.text((x+10,8),arms[j],fill='#202632')
                xx=x+20+(.87*w[t,:,0]+.5*w[t,:,2]-lo)*scale
                yy=315-w[t,:,1]*scale
                d.line((x+8,315,x+392,315),fill='#818894',width=2)
                for u,v in BONES:d.line((xx[u],yy[u],xx[v],yy[v]),fill='#354d70',width=4)
                for k in (7,8,10,11):
                    d.ellipse((xx[k]-4,yy[k]-4,xx[k]+4,yy[k]+4),fill='#d77b29')
            frames.append(im)
        frames[0].save(a.out/f'step_{a.step:04d}_prompt_{i}.gif',save_all=True,append_images=frames[1:],
                       duration=100,loop=0,optimize=False)
if __name__=='__main__':main()
