"""Render matched fixed-camera videos from saved paired motions."""
import argparse,json,re,subprocess,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from verification.direct_consolidation.archived_metrics import BONES

LABELS=['air','flat stick','flat slide','forefoot stick','forefoot slide','toe stick','toe slide']
COLORS=['#7894ae','#32a16c','#e18b32','#32a16c','#e18b32','#32a16c','#e18b32']

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def render(arr,path,title):
    w0,w1,st=arr['before_world'],arr['after_world'],arr['states']
    W,H=1200,640
    # Orthographic camera and ground reference are fixed across both views.
    def project(w):return np.stack([.87*w[...,0]+.50*w[...,2],w[...,1]],-1)
    allj=np.concatenate([w0,w1]);p=project(allj)
    lo,hi=float(p[...,0].min())-.25,float(p[...,0].max())+.25
    ymax=max(1.8,float(p[...,1].max())+.15)
    scale=min(550/(hi-lo),320/ymax)
    foot=allj[:,[7,8,10,11]][...,[0,2]]
    flo=foot.reshape(-1,2).min(0)-.12;fhi=foot.reshape(-1,2).max(0)+.12
    fs=min(530/max(fhi[0]-flo[0],.1),190/max(fhi[1]-flo[1],.1))
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W}x{H}','-r','20','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',
         '-crf','22','-preset','fast',str(path)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for t in range(len(w0)):
        img=Image.new('RGB',(W,H),'#f5f6f8');d=ImageDraw.Draw(img)
        d.text((12,8),f'{title[:110]}  |  frame {t+1}/{len(w0)}',font=font,fill='#202630')
        for col,(name,world) in enumerate([('Before',w0),('After',w1)]):
            x=col*600
            d.text((x+12,34),name,font=font,fill='#202630')
            def xy(q):
                v=project(q)
                return np.stack([x+24+(v[...,0]-lo)*scale,380-v[...,1]*scale],-1)
            q=xy(world[t])
            d.line((x+12,380,x+588,380),fill='#767d87',width=2)
            for a,b in BONES:d.line([tuple(q[a]),tuple(q[b])],fill='#364153',width=4)
            for footidx,(ank,toe) in enumerate(((7,10),(8,11))):
                color=COLORS[int(st[footidx,t])]
                for j in (ank,toe):
                    xx,yy=q[j];d.ellipse((xx-5,yy-5,xx+5,yy+5),fill=color)
                d.text((x+12+footidx*285,392),('L ' if footidx==0 else 'R ')+LABELS[int(st[footidx,t])],
                       fill=color,font=font)
            d.rectangle((x+12,420,x+588,628),outline='#a9afb8',width=1)
            def fxy(v):return (x+25+(v[0]-flo[0])*fs,614-(v[1]-flo[1])*fs)
            # World-space toe traces show coherent sliding and returns.
            for side,j in enumerate((10,11)):
                points=[fxy(v) for v in world[:t+1,j][:,[0,2]]]
                color=('#2867b2','#bf4c5a')[side]
                if len(points)>1:d.line(points,fill=color,width=2)
                xx,yy=points[-1];d.ellipse((xx-4,yy-4,xx+4,yy+4),fill=COLORS[int(st[side,t])])
            d.text((x+18,422),'World toe tracks (top view)',fill='#364153',font=font)
        d.line((600,30,600,635),fill='#c3c8d0',width=2)
        proc.stdin.write(np.asarray(img).tobytes())
    proc.stdin.close()
    if proc.wait():raise RuntimeError('ffmpeg failed')

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    cases=[json.loads(f.read_text()) for f in sorted((a.run/'cases').glob('???_prior.json'))]
    out=a.run/'videos';out.mkdir(exist_ok=True)
    selected={}
    for label,pattern in [('walking',r'walk|stroll'),('running',r'run|jog'),('turning',r'turn|spin'),
                          ('stationary',r'stand|stationary|still'),('sliding',r'slid|shuffl')]:
        hits=[c for c in cases if re.search(pattern,c['caption'],re.I)]
        if hits:
            if label=='stationary':
                quiet=[c for c in hits if not re.search(r'walk|run|jog|jump|hop|sit',c['caption'],re.I)]
                selected[label]=min(quiet or hits,key=lambda c:c['before']['root_speed_m_s'])
            else:selected[label]=hits[0]
    if cases:
        selected['failure']=next((c for c in cases if c['correction']['alpha']==0),cases[0])
        selected['sustained_sliding']=max(cases,key=lambda c:max(
            (e['speed']*e['duration'] for e in c['correction']['episodes_before'].values()),default=0))
        selected['return']=max(cases,key=lambda c:max((e['temporary_return'] for e in
            c['correction']['episodes_after'].values()),default=0))
        def alternation(c):
            i=next(i for i,x in enumerate(cases) if x is c)
            with np.load(a.run/'motions'/f'{i:03d}_prior.npz') as f:
                st=f['states']>0
                return int(np.sum(np.diff(st[0].astype(int)-st[1].astype(int))!=0))
        selected['alternating']=max(cases,key=alternation)
    # Resolve panel index from the case filename rather than source identifiers.
    index={json.loads(f.read_text())['source']:f.name[:3] for f in sorted((a.run/'cases').glob('???_prior.json'))}
    manifest={}
    for label,c in selected.items():
        ix=index[c['source']];path=out/f'{label}_{c["source"]}.mp4'
        with np.load(a.run/'motions'/f'{ix}_prior.npz') as f:render(f,path,c['caption'])
        manifest[label]=dict(source=c['source'],caption=c['caption'],path=str(path),sha256=sha(path),
            alpha=c['correction']['alpha'])
    (a.run/'video_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
