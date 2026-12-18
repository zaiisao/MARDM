#!/usr/bin/env python3
"""Category, transfer-ratio and residual-distribution summaries for a completed run."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
rows=[json.loads(s) for s in (ROOT/'per_motion_results.jsonl').read_text().splitlines()]
rng=np.random.default_rng(198412)
def ci(v,n=4000):
 v=np.asarray(v,float);b=np.asarray([rng.choice(v,len(v),replace=True).mean() for _ in range(n)])
 return [float(np.percentile(b,2.5)),float(np.percentile(b,97.5))]
def metric(r,name):return r['nll_per_valid_observation_nats'][name]
groups={}
for r in rows:
 k=(r['condition_mode'],r['source'],r['generator_checkpoint'],r['generator_weights'],r['CFG'],r['timestep'],r['calibration']);groups.setdefault(k,{}).setdefault(r['panel_index'],[]).append(r)
cat={}
for k,by in groups.items():
 name='|'.join(map(str,k));cat[name]={}
 for category in sorted({a[0]['category'] for a in by.values()}):
  pids=[pid for pid,a in by.items() if a[0]['category']==category];cat[name][category]={'n_motions':len(pids)}
  for c in ('height','pitch','velocity','total'):
   v=[np.mean([metric(r,c) for r in by[pid]]) for pid in pids];cat[name][category][c]={'mean':float(np.mean(v)),'ci95':ci(v)}
transfer={}
for mode in ('teacher_conditioned','text_prior'):
 for cfg in (1.,4.5):
  pkgen=(mode,'full_MAR_generation','P0','ema',cfg,None,'J3_common');jkgen=(mode,'full_MAR_generation','J3','ema',cfg,None,'J3_common')
  if pkgen not in groups or jkgen not in groups:continue
  pids=sorted(set(groups[pkgen])&set(groups[jkgen]));g={pid:{c:np.mean([metric(r,c) for r in groups[pkgen][pid]])-np.mean([metric(r,c) for r in groups[jkgen][pid]]) for c in ('height','pitch','velocity','total')} for pid in pids};transfer[f'{mode}|CFG{cfg}']={}
  for t in (0,4,9,19,29,39,49):
   pk=(mode,'training_two_call_DDIM','P0','ema',None,t,'J3_common');jk=(mode,'training_two_call_DDIM','J3','ema',None,t,'J3_common')
   if pk not in groups or jk not in groups:continue
   common=sorted(set(pids)&set(groups[pk])&set(groups[jk]));one={}
   for c in ('height','pitch','velocity','total'):
    proxy=np.array([np.mean([metric(r,c) for r in groups[pk][pid]])-np.mean([metric(r,c) for r in groups[jk][pid]]) for pid in common]);full=np.array([g[pid][c] for pid in common]);pmean=float(proxy.mean());fmean=float(full.mean());pci=ci(proxy);eligible=pmean>0.01 and pci[0]>0
    one[c]={'n_motions':len(common),'proxy_P0_minus_J3':pmean,'proxy_ci95':pci,'full_generation_P0_minus_J3':fmean,'full_generation_ci95':ci(full),'fraction_motions_proxy_improved':float(np.mean(proxy>0)),'fraction_motions_generation_improved':float(np.mean(full>0)),'transfer_ratio':fmean/pmean if eligible else None,'ratio_interpretable':bool(eligible)}
   transfer[f'{mode}|CFG{cfg}'][str(t)]=one
(ROOT/'category_breakdown.json').write_text(json.dumps(cat,indent=2)+'\n');(ROOT/'transfer_ratios.json').write_text(json.dumps(transfer,indent=2)+'\n')
sel=[]
for k,by in groups.items():
 mode,source,ck,w,cfg,t,cal=k
 if cal!='J3_common':continue
 if source in ('recorded_ground_truth','AE_reconstruction'):label=source
 elif source=='training_two_call_DDIM' and w=='ema' and t in (0,19,49):label=f'proxy {ck} t={t}'
 elif source=='full_MAR_generation':label=f'{mode} {ck} CFG={cfg}'
 else:continue
 vals=[sum(r['quadratic_per_valid_observation'].values()) for arr in by.values() for r in arr];sel.append((label,vals))
fig,ax=plt.subplots(figsize=(9,5))
for label,v in sel:
 x=np.sort(np.asarray(v,float));ax.plot(x,np.arange(1,len(x)+1)/len(x),label=label,lw=1.1)
ax.set(xlabel='Quadratic physical residual energy per valid observation',ylabel='ECDF',title='Physical residual energy distributions');ax.set_ylim(0,1);ax.grid(alpha=.25);ax.legend(fontsize=6,ncol=3);fig.tight_layout();fig.savefig(ROOT/'physical_residual_energy_ecdf.png',dpi=160);plt.close(fig)
print('wrote category breakdown, transfer ratios, residual ECDF')
