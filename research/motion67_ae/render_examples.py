"""Matched full-body and foot-close-up animations for selected primary-panel cases."""
import json,sys
from pathlib import Path
import numpy as np,csv,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,FFMpegWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from models.AE import AE_models
import panel,motion67
from offline_analysis import ROOT,OUT,HIST,prepare,decode_pred
COL={'ground_truth':'#222222','native':'#386cb0','cawd':'#f28e2b','motion67':'#2ca25f'}
PARENT=panel.PARENT;CHILD=panel.CHILD

def main():
 device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');rows=list(csv.DictReader((OUT/'offline/per_motion.csv').open()));panelrows=[r for r in rows if r['panel']=='primary' and int(r['step'])==10000]
 arms={a:{r['motion_id']:r for r in panelrows if r['arm']==a} for a in ['native','cawd','motion67']}; common=sorted(arms['native'].keys()&arms['cawd'].keys()&arms['motion67'].keys())
 foot=max(common,key=lambda i:float(arms['cawd'][i]['planted_speed_pred_rms_cm_s'])-float(arms['motion67'][i]['planted_speed_pred_rms_cm_s']))
 root=max(common,key=lambda i:float(arms['motion67'][i]['root_velocity_rmse_horizontal_cm_s'])-float(arms['cawd'][i]['root_velocity_rmse_horizontal_cm_s']))
 bone=max(common,key=lambda i:float(arms['motion67'][i]['bone_rmse_cm'])-float(arms['cawd'][i]['bone_rmse_cm']))
 # Typical case: closest to median standardized foot, root and bone paired differences.
 diffs={i:np.array([float(arms['cawd'][i]['planted_speed_pred_rms_cm_s'])-float(arms['motion67'][i]['planted_speed_pred_rms_cm_s']),float(arms['motion67'][i]['root_velocity_rmse_horizontal_cm_s'])-float(arms['cawd'][i]['root_velocity_rmse_horizontal_cm_s']),float(arms['motion67'][i]['bone_rmse_cm'])-float(arms['cawd'][i]['bone_rmse_cm'])]) for i in common}
 mat=np.stack([diffs[i] for i in common]);med=np.median(mat,axis=0);scale=np.maximum(np.median(abs(mat-med),axis=0),1e-5);typical=min(common,key=lambda i:float(np.abs((diffs[i]-med)/scale).sum()))
 cases=[('largest_planted_speed_gain',foot),('largest_root_velocity_regression',root),('largest_bone_regression',bone),('median_paired_case',typical)]
 hist=np.load(HIST);id_idx={str(x):j for j,x in enumerate(hist['motion_ids'])};out=OUT/'offline/animations';out.mkdir(exist_ok=True);manifest=[]
 all_models={}
 for arm in ['native','cawd','motion67']:
  stats=np.load(OUT/arm/'normalizer.npz');model=AE_models['AE_Model'](input_width=67).to(device).eval();model.load_state_dict(torch.load(OUT/arm/'ae_step10000.pt',map_location=device,weights_only=False)['model']);model.requires_grad_(False);all_models[arm]=(model,stats['mean'],stats['std'])
 for label,mid in cases:
  idx=id_idx[mid];n=int(hist['lengths'][idx])//4*4;raw=hist['reference'][idx,:n].astype(np.float64);ref=panel.ric(raw);motions={'ground_truth':ref}
  for arm,(model,mu,sd) in all_models.items():
   with torch.no_grad():motions[arm]=decode_pred(model(prepare(raw,arm,mu,sd,device)),arm,mu,sd)
  # Shared world axes and a fixed forward coordinate for all four panels.
  xyz=np.concatenate([w.reshape(-1,3) for w in motions.values()]);lo=xyz.min(0);hi=xyz.max(0);margin=np.array([.12,.10,.12]);lo-=margin;hi+=margin;lo[1]=min(lo[1],-.06);hi[1]=max(hi[1],2.1)
  disp=ref[-1,0,[0,2]]-ref[0,0,[0,2]]
  if np.linalg.norm(disp)<1e-5:disp=np.diff(ref[:,0][:,[0,2]],axis=0).mean(0)
  if np.linalg.norm(disp)<1e-5:disp=np.array([1.,0.])
  forward=disp/np.linalg.norm(disp);origin=ref[:,0][:,[0,2]].mean(0)
  feet=np.concatenate([w[:,[7,8,10,11],:] for w in motions.values()]);q=(feet[..., [0,2]]-origin)@forward;fmin=float(q.min()-.08);fmax=float(q.max()+.08);ymin=float(min(-.04,feet[...,1].min()-.04));ymax=float(feet[...,1].max()+.06)
  fig=plt.figure(figsize=(14,7));axes3=[fig.add_subplot(2,4,j+1,projection='3d') for j in range(4)];axes2=[fig.add_subplot(2,4,j+5) for j in range(4)];names=['ground_truth','native','cawd','motion67'];full={};footplots={}
  for name,ax,ax2 in zip(names,axes3,axes2):
   col=COL[name];ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_zlim(lo[2],hi[2]);ax.set_box_aspect((hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]));ax.view_init(elev=16,azim=-72);ax.set_xlabel('X');ax.set_ylabel('Y');ax.set_zlabel('Z');ax.set_title(name.replace('_',' ').title());ax.plot([lo[0],hi[0]],[0,0],[lo[2],lo[2]],color='#bbbbbb',lw=.5)
   plane=Poly3DCollection([[(lo[0],0,lo[2]),(hi[0],0,lo[2]),(hi[0],0,hi[2]),(lo[0],0,hi[2])]],alpha=.12,facecolor='#9e9e9e',edgecolor='none');ax.add_collection3d(plane)
   lines=[ax.plot([],[],[],color=col,lw=2.2)[0] for _ in CHILD];sc=ax.scatter([],[],[],color=col,s=12);full[name]=(lines,sc)
   ax2.set_xlim(fmin,fmax);ax2.set_ylim(ymin,ymax);ax2.axhline(0,color='#555555',lw=1);ax2.grid(alpha=.2);ax2.set_xlabel('Forward displacement (m)');ax2.set_ylabel('Height (m)');ax2.set_title('Foot close-up')
   fline=[ax2.plot([],[],color=col,lw=2,marker='o',ms=3)[0] for _ in range(2)];pads=ax2.scatter([],[],color=col,marker='D',s=18);footplots[name]=(fline,pads)
  title=fig.suptitle(f'{label.replace("_"," ").title()} — HumanML3D {mid} — frame 0/{n-1}',fontsize=13)
  def update(t):
   title.set_text(f'{label.replace("_"," ").title()} — HumanML3D {mid} — frame {t}/{n-1}')
   for name in names:
    w=motions[name][t];lines,sc=full[name]
    for j,(child,parent) in enumerate(zip(CHILD,PARENT)):
     seg=w[[child,parent]];lines[j].set_data(seg[:,0],seg[:,1]);lines[j].set_3d_properties(seg[:,2])
    sc._offsets3d=(w[:,0],w[:,1],w[:,2])
    fl,pad=footplots[name]
    for f,(ank,toe) in enumerate([(7,10),(8,11)]):
     pair=w[[ank,toe]];coord=(pair[:,[0,2]]-origin)@forward;fl[f].set_data(coord,pair[:,1])
    pp=panel.support(w[None])[0];coord=(pp[:,[0,2]]-origin)@forward;pad.set_offsets(np.column_stack((coord,pp[:,1])))
   return []
  ani=FuncAnimation(fig,update,frames=n,interval=50,blit=False);path=out/f'{label}_{mid}.mp4';ani.save(path,writer=FFMpegWriter(fps=20,codec='libx264',extra_args=['-pix_fmt','yuv420p']),dpi=100);plt.close(fig)
  manifest.append(dict(case=label,motion_id=mid,path=str(path.relative_to(ROOT)),frames=n,fps=20,largest_foot_gain_cm_s=diffs[mid][0],root_velocity_regression_cm_s=diffs[mid][1],bone_rmse_regression_cm=diffs[mid][2],camera='elev 16, azim -72; shared fixed world limits across all arms',ground_y=0))
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
