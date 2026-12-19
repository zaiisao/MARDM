"""Render synchronized native generation examples from saved server-side arrays."""
from pathlib import Path
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from utils.motion_process import recover_from_ric
from utils.motion_process import t2m_kinematic_chain
from vg_common import OUT

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default=OUT+'/evaluation');a=p.parse_args()
 root=Path(a.root);arms=('P0','A','B','C','D');out=root.parent/'videos';out.mkdir(exist_ok=True)
 torch.set_num_threads(2)
 for cond in ('standing','recorded','manual'):
  filename='standing_examples.npz' if cond=='standing' else 'ema_cfg1_'+cond+'_seed0_examples.npz'
  sets=[np.load(root/arm/filename) for arm in arms]
  for case in (range(1) if cond=='standing' else range(1,5)):
   ns=[int(q['lengths'][case]) for q in sets]
   js=[]
   for q,n in zip(sets,ns):
    x=torch.from_numpy(q['motion'][case:case+1,:n]*q['std']+q['mean'])
    js.append(recover_from_ric(x,22)[0].numpy())
   fig,axs=plt.subplots(1,5,figsize=(15,3.5));fig.subplots_adjust(wspace=.02,left=.01,right=.99,top=.88,bottom=.02)
   lines=[]
   for ax,arm in zip(axs,arms):
    ax.set(xlim=(-1.1,1.1),ylim=(-.15,1.95),aspect='equal');ax.axis('off');ax.set_title(arm)
    ax.axhline(0,color='gray',lw=.8)
    lines.append([ax.plot([],[],lw=2,color=('#c44e52' if k in (1,3) else '#356a9a'))[0]
                  for k in range(len(t2m_kinematic_chain))])
   title=fig.suptitle('')
   path=out/(cond+'_'+str(sets[0]['ids'][case])+'.mp4')
   with FFMpegWriter(fps=10,metadata={'title':'PhysMARD native generation'},bitrate=1800).saving(fig,str(path),100) as writer:
    for t in range(0,min(ns),2):
     for ai,(j,ls) in enumerate(zip(js,lines)):
      # Follow horizontal root and project diagonally to retain depth.
      xyz=j[t].copy();xyz[:,0]-=xyz[0,0];xyz[:,2]-=xyz[0,2]
      xx=xyz[:,0]+.45*xyz[:,2]
      for line,chain in zip(ls,t2m_kinematic_chain):
       line.set_data(xx[chain],xyz[chain,1])
     title.set_text(f"{cond} | {sets[0]['ids'][case]} | {t/20:.2f}s | CFG 1")
     writer.grab_frame()
   plt.close(fig);print(path,flush=True)
if __name__=='__main__':main()
