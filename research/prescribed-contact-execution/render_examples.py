"""Render small synchronized update-2000 plan pairs from saved world arrays."""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D  # registers the 3-D projection

ROOT = Path("/disk2/janine/mardm_prescribed_contact_execution/step_2000")
SEED = 2026122901
ARMS = "ABCD"
CASES = {
    "lift_left_vs_right": ["02_lift_left_early", "03_lift_right_early"],
    "lift_early_vs_late": ["02_lift_left_early", "04_lift_left_late"],
    "alternate_side": ["06_alternate_left_first", "07_alternate_right_first"],
    "slide_left_vs_right": ["08_slide_left", "09_slide_right"],
    "toe_left_vs_right": ["12_left_toe_support", "13_right_toe_support"],
    "jump": ["14_jump"],
    "walk_first_side": ["15_walk_left_first", "16_walk_right_first"],
    "bilateral_forefoot": ["11_rise_onto_forefeet"],
}
EDGES = [(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(7,10),(8,11),
         (9,12),(12,15),(12,13),(12,14),(13,16),(14,17),(16,18),(17,19),(18,20),(19,21)]
COLORS = {0:"#2980d9", 1:"#2caa55", 2:"#e68a19", 3:"#2caa55", 4:"#e68a19", 5:"#2caa55", 6:"#e68a19"}


def main():
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,default=ROOT.parent/"visuals_step2000"); p.add_argument("--case",choices=CASES)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    for name,plans in CASES.items():
        if a.case and name!=a.case: continue
        clips=[]
        for plan in plans:
            for arm in ARMS:
                path=ROOT/f"arm_{arm}"/plan/f"seed_{SEED}.npz"
                with np.load(path,allow_pickle=False) as z: clips.append((arm,plan,z["world"].copy(),z["states"].copy(),z["posterior_learned"].argmax(-1)))
        T=clips[0][2].shape[0]
        if any(x[2].shape[0]!=T for x in clips): raise ValueError(f"unmatched lengths: {name}")
        xyz=np.concatenate([x[2] for x in clips]); lo=xyz.min((0,1)); hi=xyz.max((0,1));
        span=np.maximum(hi-lo,.5); pad=.12*span
        rows=len(plans); cols=len(ARMS); fig=plt.figure(figsize=(4.3*cols,3.4*rows+1.0))
        axes=[]; artists=[]
        for r,plan in enumerate(plans):
            for c,arm in enumerate(ARMS):
                ax=fig.add_subplot(rows,cols,r*cols+c+1,projection="3d"); axes.append(ax)
                idx=r*cols+c; world=clips[idx][2]
                lines=[]
                for edge in EDGES:
                    line,=ax.plot([],[],[],lw=2.0,color="#515a63",solid_capstyle="round"); lines.append(line)
                ankle,=ax.plot([],[],[],marker="o",ms=3,color="#20252b",linestyle="none")
                toe,=ax.plot([],[],[],marker="^",ms=3,color="#20252b",linestyle="none")
                ax.set_xlim(lo[0]-pad[0],hi[0]+pad[0]); ax.set_ylim(lo[2]-pad[2],hi[2]+pad[2]); ax.set_zlim(min(0,lo[1])-pad[1],hi[1]+pad[1])
                ax.view_init(elev=13,azim=-68); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
                ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")
                ax.set_title(f"{arm} | {plan[3:]}",fontsize=8)
                artists.append((lines,ankle,toe))
        for ax in axes:
            xx,zz=np.meshgrid([lo[0]-pad[0],hi[0]+pad[0]],[lo[2]-pad[2],hi[2]+pad[2]])
            yy=np.zeros_like(xx); ax.plot_surface(xx,zz,yy,alpha=.13,color="#777777",shade=False)
        timeline=fig.add_axes([.08,.035,.84,.08]); timeline.set_xlim(0,T-1); timeline.set_ylim(-.5,2*rows-.5); timeline.set_yticks(range(2*rows));
        timeline.set_yticklabels([f"{plan[3:12]} {'L' if foot==0 else 'R'}" for plan in plans for foot in (0,1)],fontsize=7)
        timeline.set_xticks(np.arange(0,T,20)); timeline.set_xlabel("frame at 20 Hz"); timeline.grid(axis="x",alpha=.2)
        for r,plan in enumerate(plans):
            states=clips[r*cols][3]
            for foot in (0,1):
                labels=states[foot]; changes=np.r_[0,np.flatnonzero(labels[1:]!=labels[:-1])+1,T]
                for start,end in zip(changes[:-1],changes[1:]):
                    timeline.broken_barh([(int(start),int(end-start))],(2*r+foot-.33,.66),facecolors=COLORS[int(labels[start])])
        vlines=[timeline.axvline(0,color="#222222",lw=.8) for _ in range(2*rows)]
        fig.suptitle(f"{name} — raw update 2000, seed {SEED}; world X/Z horizontal, Y vertical",fontsize=12)
        fig.text(.5,.125,"contact colors: AIR blue · STICK green · SLIDE orange | ankle ●  toe ▲",ha="center",fontsize=9)
        def update(frame):
            for clip,pack in zip(clips,artists):
                world,state=clip[2],clip[3]; lines,ankle,toe=pack
                for j,(i,k) in enumerate(EDGES):
                    lines[j].set_data_3d([world[frame,i,0],world[frame,k,0]],[world[frame,i,2],world[frame,k,2]],[world[frame,i,1],world[frame,k,1]])
                    if (i,k)==(7,10): lines[j].set_color(COLORS[int(state[0,frame])])
                    elif (i,k)==(8,11): lines[j].set_color(COLORS[int(state[1,frame])])
                ankle.set_data_3d(world[frame,[7,8],0],world[frame,[7,8],2],world[frame,[7,8],1])
                toe.set_data_3d(world[frame,[10,11],0],world[frame,[10,11],2],world[frame,[10,11],1])
            for line in vlines: line.set_xdata([frame,frame])
            return []
        anim=FuncAnimation(fig,update,frames=T,interval=50,blit=False)
        anim.save(a.out/f"{name}.gif",writer=PillowWriter(fps=20),dpi=60)
        plt.close(fig)
        print(a.out/f"{name}.gif",flush=True)


if __name__=="__main__": main()
