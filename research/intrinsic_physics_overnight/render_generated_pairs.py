"""Synchronized A/B videos from saved diffusion-generated world arrays."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,FFMpegWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT=Path('/disk2/janine/sogang_intrinsic_physics_overnight_20261224/runs_v4')
NATIVE=Path('/disk2/janine/sogang_human_rewrite_gradient_conflict_20261224')
OUT=Path(__file__).resolve().parent/'results/generated_motion_audit/animations'
PAIRS=[('intrinsic_c001','Intrinsic Motion67 MARDM',ROOT/'control/generated_historical8_1000.npz',ROOT/'c_0.001/generated_historical8_1000.npz','Control','c_PIDM=0.001'),('native_c01','Native MARDM',NATIVE/'control/generated_1000.npz',NATIVE/'c_0.01/generated_1000.npz','Control','c_PIDM=0.01')]
BONES=[(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),(9,12),(12,15),(9,13),(13,16),(16,18),(18,20),(9,14),(14,17),(17,19),(19,21)]
PROMPTS=['walk forward','run forward','walk in a circle','stand and wave arms','jump in place','dance and step side to side','walk backwards','slide sideways']
SELECT=[1,3,4,5]
COLORS=['#3873a8','#bf623f']

def make_one(tag,label,pa,pb,left,right,j):
    a=np.load(pa);b=np.load(pb);n=min(int(a['lengths'][j]),int(b['lengths'][j]));ws=[a['world'][j,:n],b['world'][j,:n]]
    allw=np.concatenate(ws);lo=allw.min((0,1));hi=allw.max((0,1));margin=np.array([.12,.12,.12]);lo-=margin;hi+=margin;lo[1]=min(0.,lo[1]);hi[1]=max(1.9,hi[1])
    root_disp=ws[0][-1,0,[0,2]]-ws[0][0,0,[0,2]];forward=root_disp/(np.linalg.norm(root_disp)+1e-12) if np.linalg.norm(root_disp)>.05 else np.array([1.,0.]);origin=ws[0][:,0][:,[0,2]].mean(0)
    feet=np.concatenate([w[:,[7,8,10,11]] for w in ws]);q=(feet[..., [0,2]]-origin)@forward;fx=(float(q.min())-.10,float(q.max())+.10);fy=(float(feet[...,1].min())-.04,float(feet[...,1].max())+.08)
    # 12x6.4 at 95 dpi yields even H.264 dimensions.
    fig=plt.figure(figsize=(12,6.4));axs=[];footaxs=[];lines=[];connectors=[];ankle_dots=[];toe_dots=[];foot_labels=[];scats=[]
    for k,(w,arm,col) in enumerate(zip(ws,[left,right],COLORS)):
        # Matplotlib's vertical screen axis is Z. Map world (X,Y,Z) to
        # plotting (X,Z,Y), so physical height Y is upright and the ground is
        # the plotting z=0 plane.
        ax=fig.add_subplot(2,2,k+1,projection='3d');axs.append(ax);ax.set_title(arm)
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[2],hi[2]);ax.set_zlim(lo[1],hi[1])
        ax.set_box_aspect(np.maximum([hi[0]-lo[0],hi[2]-lo[2],hi[1]-lo[1]],.1))
        ax.view_init(elev=18,azim=-72);ax.set_xlabel('');ax.set_ylabel('');ax.set_zlabel('')
        ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([]);ax.grid(False)
        ax.plot([lo[0],hi[0]],[lo[2],lo[2]],[0,0],color='#888',lw=.6)
        plane=Poly3DCollection([[(lo[0],lo[2],0),(hi[0],lo[2],0),(hi[0],hi[2],0),(lo[0],hi[2],0)]],alpha=.10,facecolor='#888',edgecolor='none');ax.add_collection3d(plane)
        ls=[ax.plot([],[],[],color=col,lw=2.3)[0] for _ in BONES];sc=ax.scatter([],[],[],color=col,s=12);lines.append(ls);scats.append(sc)
        ax2=fig.add_subplot(2,2,k+3);footaxs.append(ax2);ax2.set_xlim(*fx);ax2.set_ylim(*fy);ax2.axhline(0,color='#555',lw=1);ax2.grid(alpha=.2);ax2.set_xlabel('Horizontal distance along reference (m)');ax2.set_ylabel('Height (m)');ax2.set_title('Ankle ○ — Toe ▲; left blue, right orange',fontsize=10)
        conn=[ax2.plot([],[],color=c,lw=2.5)[0] for c in ('#3873a8','#bf623f')];connectors.append(conn)
        ank=ax2.scatter([],[],s=36,marker='o',facecolors='white',linewidths=1.8,zorder=5);ank.set_edgecolors(['#3873a8','#bf623f']);ankle_dots.append(ank)
        toe=ax2.scatter([],[],s=38,marker='^',zorder=5);toe.set_facecolors(['#3873a8','#bf623f']);toe_dots.append(toe)
        labels=[ax2.text(0,0,'',fontsize=7,weight='bold') for _ in range(4)];foot_labels.append(labels)
    title=fig.suptitle(f'{label} — prompt: “a person {PROMPTS[j]}” — generated frame 0/{n-1}',fontsize=13)
    def update(t):
        title.set_text(f'{label} — prompt: “a person {PROMPTS[j]}” — generated frame {t}/{n-1}')
        for k,w in enumerate(ws):
            for line,(u,v) in zip(lines[k],BONES):
                seg=w[t,[u,v]];line.set_data(seg[:,0],seg[:,2]);line.set_3d_properties(seg[:,1])
            scats[k]._offsets3d=(w[t,:,0],w[t,:,2],w[t,:,1])
            ankle_xy=[];toe_xy=[]
            for foot,(ankle,toe) in enumerate(((7,10),(8,11))):
                pair=w[t,[ankle,toe]];x=(pair[:,[0,2]]-origin)@forward;y=pair[:,1]
                connectors[k][foot].set_data(x,y)
                ankle_xy.append([x[0],y[0]]);toe_xy.append([x[1],y[1]])
                base=foot*2;foot_labels[k][base].set_position((x[0]+.025,y[0]+.012));foot_labels[k][base].set_text(('L' if foot==0 else 'R')+' ankle')
                foot_labels[k][base+1].set_position((x[1]+.025,y[1]-.025));foot_labels[k][base+1].set_text(('L' if foot==0 else 'R')+' toe')
            ankle_dots[k].set_offsets(np.asarray(ankle_xy));toe_dots[k].set_offsets(np.asarray(toe_xy))
        return []
    ani=FuncAnimation(fig,update,frames=n,interval=50,blit=False);path=OUT/f'{tag}_prompt{j:02d}_{PROMPTS[j].replace(" ","_")}.mp4';ani.save(path,writer=FFMpegWriter(fps=20,codec='libx264',extra_args=['-pix_fmt','yuv420p']),dpi=95);plt.close(fig)
    return dict(comparison=tag,label=label,prompt_index=j,prompt=PROMPTS[j],frames=n,fps=20,path=str(path.name),video='actual diffusion-generated world coordinates',camera='shared within A/B pair: elev 18, azim -72, fixed limits; plotted as X,Z,height-Y',ground_y_m=0)

def main():
    OUT.mkdir(parents=True,exist_ok=True);manifest=[]
    for tag,label,pa,pb,left,right in PAIRS:
        aa=np.load(pa);bb=np.load(pb)
        if not all(np.array_equal(aa[k],bb[k]) for k in ('states','geometry','lengths')):raise ValueError(f'unmatched {tag} arrays')
        for j in SELECT:manifest.append(make_one(tag,label,pa,pb,left,right,j))
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
