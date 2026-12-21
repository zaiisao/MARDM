"""Render matched native-generation examples from retained world-coordinate arrays."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from verification.direct_consolidation.archived_metrics import BONES

def render(path,out):
    with np.load(path) as f:
        worlds={k:f[k] for k in ('correct','shifted','side_swapped','slide_swapped')}
        lens=f['lengths'];sources=f['sources'];states=f['states']
    out.mkdir(parents=True,exist_ok=True)
    for j in range(min(2,len(lens))):
        # Matched correct and shifted plans, fixed camera in each view.
        seq=[worlds[k][j,:lens[j]] for k in ('correct','shifted')]
        allw=np.concatenate(seq)
        center=allw[:,0].mean(0)
        frames=[]
        for t in range(0,int(lens[j]),2):
            im=Image.new('RGB',(800,340),'white');d=ImageDraw.Draw(im)
            for col,(name,w) in enumerate(zip(('correct','shifted'),seq)):
                x0=col*400
                d.text((x0+8,5),f'{sources[j]}  {name}  frame {t}',fill='black')
                def full(p):
                    return (x0+200+int((p[0]-center[0])*100),210-int(p[1]*100))
                d.line((x0+5,210,x0+395,210),fill='gray')
                for a,b in BONES:d.line((full(w[t,a]),full(w[t,b])),fill='#225588',width=3)
                d.text((x0+8,220),'Foot close-up (root centered)',fill='black')
                root=w[t,0]
                def foot(p):return (x0+200+int((p[0]-root[0])*210),320-int(p[1]*210))
                d.line((x0+5,320,x0+395,320),fill='gray')
                for a,b in ((7,10),(8,11)):
                    d.line((foot(w[t,a]),foot(w[t,b])),fill='red' if a==7 else 'blue',width=4)
                d.text((x0+8,240),'Plan L/R '+str(states[j,:,t].tolist()),fill='black')
            frames.append(im)
        frames[0].save(out/f'{sources[j]}.gif',save_all=True,append_images=frames[1:],duration=100,loop=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();render(a.input,a.out)
