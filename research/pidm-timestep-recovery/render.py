"""Render paired fixed-plan CFG=1 comparisons with foot annotations."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.motion_process import recover_from_ric
from models.foot_contact.geometry import support_point_positions,FootState
from models.foot_contact.semantics import support_indices
EDGES=[(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(9,10),(9,11),(9,12),(12,13),(12,14),(12,15),(13,16),(14,17),(16,18),(17,19),(18,20),(19,21)]
def project(j):return np.stack((j[...,0]-.35*j[...,2],j[...,1]+.35*j[...,2]),axis=-1)
def main():
 p=argparse.ArgumentParser();p.add_argument('--evaluation',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 ev=Path(a.evaluation);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 base=ROOT/'research/physical-likelihood-transfer/per_motion_results.jsonl'
 def read(path,model):
  d={}
  for line in path.open():
   r=json.loads(line)
   if r['source']=='full_MAR_generation' and r['condition_mode']=='teacher_conditioned' and r['CFG']==1 and r['seed_slot']==0 and r['generator_checkpoint']==model and r['generator_weights']=='ema' and r['calibration']=='J3_common':d[r['panel_index']]=r
  return d
 old=read(base,'J3');new=read(ev/'per_motion_results.jsonl','PIDM')
 common=[i for i in old if i in new]
 def speed(r):return r['sticking_speed_cm_s'].get('mean') or 0.
 delta={i:speed(old[i])-speed(new[i]) for i in common if old[i]['sticking_speed_cm_s']['n'] and new[i]['sticking_speed_cm_s']['n']}
 selected={39:'historical ab03',167:'historical ab09'}
 for cat in ('stationary','walking','running','dancing'):
  ids=[i for i in delta if new[i]['category']==cat]
  if ids:
   for i,why in ((max(ids,key=delta.get),'largest improvement'),(min(ids,key=delta.get),'largest deterioration'),(min(ids,key=lambda i:abs(delta[i])),'smallest change')):
    selected.setdefault(i,cat+' '+why)
 tm=np.load('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz',allow_pickle=False) # panel identity only
 del tm
 em=np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_mean.npy')
 es=np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_std.npy')
 manifest=[]
 for path in sorted((ev/'visual_arrays').glob('group_*.npz')):
  with np.load(path) as z:
   for j,idx in enumerate(z['indices']):
    idx=int(idx)
    if idx not in selected:continue
    n=int(z['lengths'][j]);states=torch.tensor(z['states'][j,:,:n],dtype=torch.long);g=torch.tensor(z['geometry'][j]).reshape(2,6)
    motions=[];speeds=[];heights=[]
    for key in ('old','new'):
     motion=torch.tensor(z[key][j:j+1,:n]*es+em).float()
     joints=recover_from_ric(motion,22)[0]
     ankle=joints[:,[7,8]].transpose(0,1);toe=joints[:,[10,11]].transpose(0,1)
     pts=support_point_positions(ankle,toe,g)
     ci=support_indices(states);chosen=pts.gather(2,ci[...,None,None].expand(-1,-1,1,3)).squeeze(2)
     vel=torch.zeros((2,n));vel[:,1:]=torch.linalg.vector_norm(torch.diff(chosen[:,:,(0,2)],dim=1),dim=-1)*2000
     motions.append(joints.numpy());speeds.append(vel.numpy());heights.append(chosen[...,1].numpy()*100)
    proj=[project(x) for x in motions];lo=np.concatenate(proj).min((0,1))-.25;hi=np.concatenate(proj).max((0,1))+.25
    fig,axes=plt.subplots(1,2,figsize=(10,5.2),dpi=85);lines=[];labels=[]
    for ax,title in zip(axes,('Constant variance J3','Timestep-dependent J3')):
     ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),title=title);ax.set_aspect('equal');ax.grid(alpha=.15)
     lines.append([ax.plot([],[],lw=2,color='#35689a')[0] for _ in EDGES])
     labels.append(ax.text(.02,.98,'',transform=ax.transAxes,va='top',fontsize=8,bbox=dict(facecolor='white',alpha=.8)))
    fig.suptitle(f"Panel {idx}  {new[idx]['category']}  CFG 1")
    fig.tight_layout(rect=(0,0,1,.94));dest=out/f'panel_{idx:03d}.mp4'
    writer=FFMpegWriter(fps=20,codec='libx264',bitrate=1500,extra_args=['-pix_fmt','yuv420p'])
    with writer.saving(fig,str(dest),dpi=85):
     for t in range(n):
      for m in range(2):
       for line,(u,v) in zip(lines[m],EDGES):line.set_data(proj[m][t,[u,v],0],proj[m][t,[u,v],1])
       labels[m].set_text('\n'.join(f"{side}: {FootState(int(states[k,t])).name}\n{speeds[m][k,t]:.1f} cm/s  {heights[m][k,t]:.1f} cm" for k,side in enumerate(('L','R'))))
      writer.grab_frame()
    plt.close(fig)
    manifest.append({'file':str(dest),'panel_index':idx,'selection':selected[idx],'old_minus_new_cm_s':delta.get(idx)})
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
