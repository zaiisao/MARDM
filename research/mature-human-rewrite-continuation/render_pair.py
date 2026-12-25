"""Render matched diffusion-generated A/B full-body and ankle-to-toe animations."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

BONES=[(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),
       (9,12),(12,15),(9,13),(13,16),(16,18),(18,20),(9,14),(14,17),(17,19),(19,21)]
ARMS=[('reconstruction','A  Reconstruction only','#315f9b'),
      ('physics_c_0.0003890523122530724','B  Reconstruction + PIDM','#c05a3c')]
C={'left':'#d64c4c','right':'#3478bd','ankle':'#f3b339','toe':'#273849'}

def mapped(v,lo,hi,start,end):
    return start+(v-lo)/(max(hi-lo,1e-6))*(end-start)

def draw_text(d,pos,s,fill='#202632',anchor=None):d.text(pos,s,fill=fill,anchor=anchor)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--step',type=int,default=5000);p.add_argument('--fps',type=int,default=10)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    files=[a.root/arm/f'generated_{a.step:04d}.npz' for arm,_,_ in ARMS]
    if not all(x.exists() for x in files):raise FileNotFoundError('both matched generated arrays are required')
    z=[np.load(x) for x in files]
    if not np.array_equal(z[0]['states'],z[1]['states']) or not np.array_equal(z[0]['geometry'],z[1]['geometry']):
        raise RuntimeError('A/B contact plans differ')
    prompts=['walk','run','jump','dance','stationary']
    ids=[0,1,4,5,8]
    for idx,tag in zip(ids,prompts):
        world=[q['world'][idx,:int(q['lengths'][idx])] for q in z]
        n=min(len(world[0]),len(world[1]));world=[w[:n] for w in world]
        allw=np.concatenate(world,axis=0)
        xmin,xmax=float(allw[...,0].min())-.25,float(allw[...,0].max())+.25
        ymin,ymax=0.,max(1.8,float(allw[...,1].max())+.15)
        W,H=960,760;panel=480;top0,top1=55,385;bot0,bot1=455,685
        full_scale=min(420/max(xmax-xmin,.5),290/max(ymax-ymin,.5))
        frames=[]
        for t in range(0,n,2):
            im=Image.new('RGB',(W,H),'#f6f7f9');d=ImageDraw.Draw(im)
            draw_text(d,(W/2,15),f'{tag.capitalize()}  |  update {a.step}  |  matched prompt and seed',anchor='mm')
            for j,((_,label,_),w) in enumerate(zip(ARMS,world)):
                ox=j*panel
                draw_text(d,(ox+18,34),label,fill=ARMS[j][2])
                # Full-body world X/Y side camera, shared bounds and ground plane.
                def fx(x):return ox+25+mapped(x,xmin,xmax,0,420)
                def fy(y):return top1-mapped(y,ymin,ymax,0,290)
                d.line((ox+25,fy(0),ox+445,fy(0)),fill='#858b94',width=2)
                for k in range(0,5):
                    val=xmin+(xmax-xmin)*k/4;px=fx(val)
                    d.line((px,fy(0),px,fy(0)+5),fill='#50565e')
                    draw_text(d,(px,fy(0)+9),f'{val:.1f}',fill='#50565e',anchor='ma')
                draw_text(d,(ox+12,top0),'Y (m)',fill='#50565e')
                draw_text(d,(ox+410,top0),'X (m)',fill='#50565e',anchor='ra')
                xy=[(fx(float(v[0])),fy(float(v[1]))) for v in w[t]]
                for u,v in BONES:
                    if (u,v) not in ((7,10),(8,11)):
                        d.line((xy[u],xy[v]),fill='#344b68',width=4)
                for jn,(x,y) in enumerate(xy):
                    if jn in (7,8,10,11):continue
                    rad=3 if jn not in (7,8,10,11) else 5
                    d.ellipse((x-rad,y-rad,x+rad,y+rad),fill='#223b57')
                for u,v,color in [(7,10,C['left']),(8,11,C['right'])]:
                    d.line((*xy[u],*xy[v]),fill=color,width=6)
                    d.ellipse((xy[u][0]-5,xy[u][1]-5,xy[u][0]+5,xy[u][1]+5),fill=C['ankle'],outline=color,width=2)
                    x,y=xy[v];d.polygon([(x,y-6),(x-5,y+4),(x+5,y+4)],fill=C['toe'])

                # Foot close-up top view follows the pair-mean pelvis, preserving matched camera.
                cx=float((world[0][t,0,0]+world[1][t,0,0])/2)
                cz=float((world[0][t,0,2]+world[1][t,0,2])/2)
                xlo,xhi=cx-.75,cx+.75;zlo,zhi=cz-.85,cz+.85
                left,right=ox+55,ox+430;up,down=bot0+15,bot1-38
                def px(x):return mapped(x,xlo,xhi,left,right)
                def py(z):return down-mapped(z,zlo,zhi,0,down-up)
                d.rectangle((left,up,right,down),outline='#aeb4bc',width=1)
                d.line((left,py(cz),right,py(cz)),fill='#d2d6db',width=1)
                d.line((px(cx),up,px(cx),down),fill='#d2d6db',width=1)
                draw_text(d,(left,bot0-4),'Foot close-up - X/Z top view',fill='#4f5864')
                draw_text(d,(left,up-3),'Z (m)',fill='#50565e')
                for k in range(3):
                    xv=xlo+(xhi-xlo)*k/2;xp=px(xv)
                    d.line((xp,down,xp,down+4),fill='#50565e')
                    draw_text(d,(xp,down+6),f'{xv:.1f}',fill='#50565e',anchor='ma')
                for ankle,toe,color,tagfoot in [(7,10,C['left'],'L'),(8,11,C['right'],'R')]:
                    ax,az=w[t,ankle,[0,2]];tx,tz=w[t,toe,[0,2]]
                    p1=(px(float(ax)),py(float(az)));p2=(px(float(tx)),py(float(tz)))
                    d.line((*p1,*p2),fill=color,width=5)
                    d.ellipse((p1[0]-6,p1[1]-6,p1[0]+6,p1[1]+6),fill=C['ankle'],outline=color,width=2)
                    d.polygon([(p2[0],p2[1]-7),(p2[0]-6,p2[1]+5),(p2[0]+6,p2[1]+5)],fill=C['toe'])
                draw_text(d,(ox+18,710),'Left red / right blue; circle = ankle, triangle = toe',fill='#4f5864')
            draw_text(d,(W/2,H-12),f'Frame {t+1}/{n}  |  {a.fps} fps',anchor='mm',fill='#59616a')
            frames.append(im)
        out=a.out/f'{tag}_step_{a.step:04d}.gif'
        frames[0].save(out,save_all=True,append_images=frames[1:],duration=round(1000/a.fps),loop=0,optimize=False)
        print(out)

if __name__=='__main__':main()
