"""Build the compact report from saved continuation evaluations."""
import csv, gzip, json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
RES=HERE/'results'
PHYS=RES/'physical'
def read_csv(path):
 path=Path(path)
 compressed=Path(str(path)+'.gz')
 if not path.exists() and compressed.exists():
  with gzip.open(compressed,'rt',newline='') as f:return list(csv.DictReader(f))
 with path.open(newline='') as f:return list(csv.DictReader(f))
per=read_csv(PHYS/'per_motion.csv')
traj=read_csv(PHYS/'trajectory_and_paired_differences.csv')
events=read_csv(PHYS/'events.csv')
plans=read_csv(PHYS/'plan_identification.csv')
train=[json.loads(x) for x in (RES/'training_progress.jsonl').read_text().splitlines()]
BASE=Path('/disk2/janine/mardm_matched_air_height_continuation/quality')
quality={}
quality[('START','raw',2000)]=json.load(open(Path(__file__).resolve().parents[1]/'mature-human-rewrite-continuation/results/historical_optimizer_recovery/quality_2000_raw/quality_B_raw_2000.json'))['values']
for arm in ('P0','P1'):
 for weights in ('raw','ema'):
  for step in ((2025,2050,2100) if weights=='raw' else (2100,)):
   f=BASE/f'{arm}_{weights}_{step}.json'
   if f.exists(): quality[(arm,weights,step)]=json.load(open(f))['values']


def num(x):
 try: return float(x)
 except (TypeError,ValueError): return np.nan

def blocks(rows,arm,step,level,metric,family=None,foot=None,readout='physical',scope='prescribed'):
 d=defaultdict(list)
 for r in rows:
  if r.get('arm')!=arm or int(r.get('step',-1))!=step or r.get('level')!=level or r.get('readout')!=readout: continue
  if r.get('scope')!=scope or (family and r.get('family')!=family) or (foot and r.get('foot')!=foot): continue
  x=num(r.get(metric))
  if np.isfinite(x): d[r['seed']].append(x)
 return {s:float(np.mean(v)) for s,v in d.items()}

def delta(a,b,seed=73001):
 common=sorted(set(a)&set(b))
 if not common:return (np.nan,np.nan,np.nan,0)
 z=np.array([b[s]-a[s] for s in common]);rng=np.random.default_rng(seed)
 sim=z[rng.integers(0,len(z),(20000,len(z)))].mean(1)
 return float(z.mean()),float(np.quantile(sim,.025)),float(np.quantile(sim,.975)),len(z)

def stats(level,metric,scale=1.,family=None,foot=None):
 values={arm:blocks(per,arm,step,level,metric,family,foot) for arm,step in [('START',2000),('P0',2100),('P1',2100)]}
 means={a:float(np.mean(list(v.values()))) if v else np.nan for a,v in values.items()}
 d,lo,hi,n=delta(values['P0'],values['P1'])
 return {k:v*scale for k,v in means.items()},(d*scale,lo*scale,hi*scale,n)

def event_blocks(kind,field):
 d=defaultdict(list)
 for arm,step in [('START',2000),('P0',2100),('P1',2100)]:
  z=defaultdict(list)
  for r in events:
   if r.get('arm')!=arm or int(r['step'])!=step or r.get('readout')!='physical_clearance' or r.get('event_class')!='AIR':continue
   if kind=='recall':
    gt=num(r['gt_events']);matched=num(r['matched_events_4f'])
    if gt>0:z[r['seed']].append((matched,gt))
   elif kind=='onset':
    m=num(r['matched_events_4f']);x=num(r[field])
    if m>0 and np.isfinite(x):z[r['seed']].append((x*m,m))
  for seed,vals in z.items():
   if kind=='recall': d[arm,step,seed]=sum(x for x,_ in vals)/sum(y for _,y in vals)
   else:d[arm,step,seed]=sum(x for x,_ in vals)/sum(y for _,y in vals)
 return {a:{s:v for (aa,st,s),v in d.items() if aa==a and st==step} for a,step in [('START',2000),('P0',2100),('P1',2100)]}

def event_stats(kind,field='onset_abs_error_frames',scale=1.):
 v=event_blocks(kind,field)
 means={a:float(np.mean(list(x.values()))) for a,x in v.items()}
 d,lo,hi,n=delta(v['P0'],v['P1'],73091)
 return {a:x*scale for a,x in means.items()},(d*scale,lo*scale,hi*scale,n)

def custom_metric(metric,scale=1.):
 values={a:blocks(per,a,st,'AIR',metric) for a,st in [('START',2000),('P0',2100),('P1',2100)]}
 means={a:float(np.mean(list(v.values()))) for a,v in values.items()}
 d,lo,hi,n=delta(values['P0'],values['P1'],73100)
 return {a:x*scale for a,x in means.items()},(d*scale,lo*scale,hi*scale,n)

def fmt(x,d=3): return '—' if not np.isfinite(x) else f'{x:.{d}f}'
def table(headers,rows):
 out=['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']
 out += ['| '+' | '.join(str(x) for x in r)+' |' for r in rows]
 return '\n'.join(out)

# Main metric tables. CIs resample eight matched seed blocks, keeping plans and feet together.

def metric_row(label,level,metric,scale=1.,digits=3,family=None,foot=None):
 m,(d,lo,hi,n)=stats(level,metric,scale,family,foot)
 return [label,fmt(m['START'],digits),fmt(m['P0'],digits),fmt(m['P1'],digits),fmt(d,digits)+f' [{fmt(lo,digits)}, {fmt(hi,digits)}] (n={n})']

def event_row(label,kind,field='onset_abs_error_frames',scale=1.,digits=3):
 m,(d,lo,hi,n)=event_stats(kind,field,scale)
 return [label,fmt(m['START'],digits),fmt(m['P0'],digits),fmt(m['P1'],digits),fmt(d,digits)+f' [{fmt(lo,digits)}, {fmt(hi,digits)}] (n={n})']

air_rows=[metric_row('Selected AIR pad height (cm)','AIR','mean_pad_height_m',100),
 metric_row('Mean minimum whole-foot clearance (cm)','AIR','mean_height_m',100),
 metric_row('Peak minimum whole-foot clearance (cm)','AIR','max_height_m',100),
 metric_row('Prescribed AIR frames above tolerance (%)','AIR','airborne_fraction',100),
 event_row('Lift event recall, onset within 4 frames (%)','recall',scale=100),
 event_row('Absolute lift onset error (frames)','onset'),
 metric_row('AIR horizontal speed (cm/s)','AIR','mean_horizontal_support_or_ankle_speed_m_s',100),
 metric_row('AIR absolute vertical speed (cm/s)','AIR','mean_abs_vertical_speed_m_s',100)]
stick_rows=[metric_row('Grounded STICK support speed (cm/s)','STICK','grounded_support_horizontal_speed_m_s',100),
 metric_row('STICK interval displacement (cm)','STICK','net_support_displacement_m',100),
 metric_row('Grounded STICK fraction (%)','STICK','grounded_fraction',100),
 metric_row('Incorrectly airborne STICK edges (%)','STICK','incorrectly_airborne_fraction',100),
 metric_row('STICK penetration fraction (%)','STICK','penetration_fraction',100),
 ['Grounded-and-stationary success rate','not separately thresholded by the existing evaluator','—','—','—']]
slide_rows=[metric_row('SLIDE horizontal support speed (cm/s)','SLIDE','mean_horizontal_support_or_ankle_speed_m_s',100),
 metric_row('SLIDE absolute vertical speed (cm/s)','SLIDE','mean_abs_vertical_speed_m_s',100),
 metric_row('Grounded SLIDE fraction (%)','SLIDE','grounded_fraction',100),
 metric_row('SLIDE interval displacement (cm)','SLIDE','net_support_displacement_m',100),
 metric_row('Grounded SLIDE horizontal speed (cm/s)','SLIDE','grounded_support_horizontal_speed_m_s',100),
 metric_row('SLIDE penetration fraction (%)','SLIDE','penetration_fraction',100)]

# Main matched quality values are a single fixed 256-motion panel; no panel bootstrap is claimed.
qrows=[]
qmetrics=[('FID','fid',1),('R-Precision top-1','r_precision_top1',100),('R-Precision top-2','r_precision_top2',100),('R-Precision top-3','r_precision_top3',100),('Matching distance','matching_score',1),('CLIP alignment','clip_score',1),('Diversity','diversity',1)]
for label,key,scale in qmetrics:
 vals=[quality[('START','raw',2000)][key],quality[('P0','raw',2100)][key],quality[('P1','raw',2100)][key]]
 qrows.append([label,*[fmt(v*scale,4 if scale==1 else 2) for v in vals],fmt((vals[2]-vals[1])*scale,4 if scale==1 else 2)])
for label,level,metric,scale in [('Root travel (m)','ROOT','root_travel_m',1),('Root speed (cm/s)','ROOT','root_horizontal_speed_m_s',100),('Non-foot joint speed (m/s)','ROOT','mean_nonfoot_joint_speed_m_s',1),('Root-relative joint ROM (m)','ROOT','mean_root_relative_joint_range_m',1)]:
 vals=[blocks(per,a,s,level,metric,scope='full') for a,s in [('START',2000),('P0',2100),('P1',2100)]]
 means=[float(np.mean(list(v.values())))*scale for v in vals]
 qrows.insert(0,[label,*[fmt(v,4) for v in means],fmt(means[2]-means[1],4)])

# Physical milestone trajectories, shared start plus 25/50/100 updates.
trajectory_rows=[]
for step in (2000,2025,2050,2100):
 for arm in (('START',) if step==2000 else ('P0','P1')):
  row=[str(step),arm]
  a=arm
  s=step
  def t(level,metric):
   z=next((x for x in traj if x['arm']==a and int(x['step'])==s and x['level']==level and x['metric']==metric and x.get('comparison','')==''),None)
   return num(z.get('mean')) if z else np.nan
  vals=[t('AIR','mean_height_m')*100,t('AIR','airborne_fraction')*100,t('STICK','grounded_support_horizontal_speed_m_s')*100,t('STICK','net_support_displacement_m')*100,t('STICK','grounded_fraction')*100,t('SLIDE','mean_horizontal_support_or_ankle_speed_m_s')*100,t('ROOT','root_horizontal_speed_m_s')*100,t('ROOT','root_travel_m')]
  row += [fmt(v,2) for v in vals]
  trajectory_rows.append(row)

quality_trajectory_rows=[]
for step in (2000,2025,2050,2100):
 arms=('START',) if step==2000 else ('P0','P1')
 for arm in arms:
  q=quality[(arm,'raw',step)]
  quality_trajectory_rows.append([step,arm,fmt(q['fid'],4),fmt(q['r_precision_top1']*100,2),fmt(q['r_precision_top2']*100,2),fmt(q['r_precision_top3']*100,2),fmt(q['matching_score'],4),fmt(q['clip_score'],4),fmt(q['diversity'],4)])

# Walking decomposition: persistent state edges, separate feet, and event timing.
walk_rows=[]
for arm,step in [('START',2000),('P0',2100),('P1',2100)]:
 for foot in ('left','right'):
  def wm(level,metric):
   z=blocks(per,arm,step,level,metric,'WALK',foot)
   return float(np.mean(list(z.values()))) if z else np.nan
  ev=[]
  for r in events:
   if r.get('arm')==arm and int(r['step'])==step and r.get('readout')=='physical_clearance' and r.get('event_class')=='AIR' and r.get('foot')==str(0 if foot=='left' else 1) and r.get('plan') in ('15_walk_left_first','16_walk_right_first'):
    ev.append(r)
  onset=[num(r['onset_abs_error_frames']) for r in ev if np.isfinite(num(r['onset_abs_error_frames']))]
  recall=[num(r['matched_events_4f'])/num(r['gt_events']) for r in ev if num(r['gt_events'])>0]
  row=[arm,step,foot,fmt(wm('AIR','mean_pad_height_m')*100),fmt(wm('AIR','mean_height_m')*100),fmt(wm('AIR','airborne_fraction')*100),fmt(wm('AIR','matched_target_above_tolerance_fraction')*100),fmt(wm('AIR','matched_opposite_grounded_fraction')*100),fmt(wm('AIR','matched_both_execution_fraction')*100),fmt(wm('STICK','grounded_support_horizontal_speed_m_s')*100),fmt(wm('STICK','incorrectly_airborne_fraction')*100),fmt(np.mean(recall)*100 if recall else np.nan),fmt(np.mean(onset) if onset else np.nan)]
  walk_rows.append(row)

walk_pair_rows=[]
for foot in ('left','right'):
 for label,level,metric,scale in [
  ('AIR pad height (cm)','AIR','mean_pad_height_m',100),
  ('AIR minimum whole-foot clearance (cm)','AIR','mean_height_m',100),
  ('AIR above-tolerance fraction (pp)','AIR','airborne_fraction',100),
  ('Target lift above tolerance, opposite STICK window (pp)','AIR','matched_target_above_tolerance_fraction',100),
  ('Opposite foot grounded in target AIR window (pp)','AIR','matched_opposite_grounded_fraction',100),
  ('Both-foot AIR/STICK execution (pp)','AIR','matched_both_execution_fraction',100),
  ('Grounded STICK support speed (cm/s)','STICK','grounded_support_horizontal_speed_m_s',100),
  ('Incorrectly airborne STICK edges (pp)','STICK','incorrectly_airborne_fraction',100)]:
  m,(d,lo,hi,n)=stats(level,metric,scale,'WALK',foot)
  walk_pair_rows.append([foot,label,fmt(m['START']),fmt(m['P0']),fmt(m['P1']),fmt(d),fmt(lo),fmt(hi),n])
for foot in ('left','right'):
 for kind,field,label in [('recall','matched_events_4f','AIR event recall within 4 frames (pp)'),('onset','onset_abs_error_frames','AIR onset absolute error (frames)')]:
  vals={}
  for arm,step in [('START',2000),('P0',2100),('P1',2100)]:
   by=defaultdict(list)
   for r in events:
    if r.get('arm')!=arm or int(r['step'])!=step or r.get('readout')!='physical_clearance' or r.get('event_class')!='AIR' or r.get('foot')!=str(0 if foot=='left' else 1) or r.get('plan') not in ('15_walk_left_first','16_walk_right_first'):continue
    if kind=='recall':
     gt=num(r['gt_events']);matched=num(r['matched_events_4f'])
     if gt>0:by[r['seed']].append((matched,gt))
    else:
     m=num(r['matched_events_4f']);x=num(r[field])
     if m>0 and np.isfinite(x):by[r['seed']].append((x*m,m))
   vals[arm]={s:(sum(x for x,_ in v)/sum(y for _,y in v)) for s,v in by.items()}
  if kind=='recall':scale=100
  else:scale=1
  m0=float(np.mean(list(vals['START'].values()))) if vals['START'] else np.nan
  mA=float(np.mean(list(vals['P0'].values()))) if vals['P0'] else np.nan
  mB=float(np.mean(list(vals['P1'].values()))) if vals['P1'] else np.nan
  d,lo,hi,n=delta(vals['P0'],vals['P1'],73133+(0 if foot=='left' else 1)+(0 if kind=='recall' else 10))
  walk_pair_rows.append([foot,label,fmt(m0*scale),fmt(mA*scale),fmt(mB*scale),fmt(d*scale),fmt(lo*scale),fmt(hi*scale),n])

# Contact-posterior confusion summaries: aggregate counts, then compute class metrics.
posterior=[]; posterior_summary=[]
class_names={'full7':['AIR','FLAT_STICK','FLAT_SLIDE','FOREFOOT_STICK','FOREFOOT_SLIDE','TOE_STICK','TOE_SLIDE'], 'behavior3':['AIR','STICK','SLIDE'], 'ground2':['AIR','GROUNDED']}
for arm in ('P0','P1'):
 for readout in ('posterior_trained_prior','posterior_uniform_prior'):
  for level,nclass in [('full7',7),('behavior3',3),('ground2',2)]:
   mats=[]
   for r in per:
    if r.get('arm')==arm and int(r['step'])==2100 and r.get('readout')==readout and r.get('level')==level and r.get('scope')=='full' and r.get('foot') in ('left','right'):
     try:mats.append(np.asarray(json.loads(r['confusion']),dtype=np.float64))
     except:pass
   if not mats:continue
   c=np.sum(mats,axis=0);tp=np.diag(c)
   prec=np.divide(tp,c.sum(0),out=np.full(nclass,np.nan),where=c.sum(0)>0)
   rec=np.divide(tp,c.sum(1),out=np.full(nclass,np.nan),where=c.sum(1)>0)
   f1=np.divide(2*prec*rec,prec+rec,out=np.full(nclass,np.nan),where=np.isfinite(prec+rec)&((prec+rec)>0))
   posterior_summary.append([arm,readout,level,int(c.sum()),fmt(np.trace(c)/max(1,c.sum()),4),fmt(np.nanmean(f1),4)])
   for i,name in enumerate(class_names[level]): posterior.append([arm,readout,level,name,int(c[i].sum()),fmt(prec[i],4),fmt(rec[i],4),fmt(f1[i],4),fmt(np.trace(c)/max(1,c.sum()),4)])

plan_id_summary=[]
for family in sorted({r['family'] for r in plans if int(r['step'])==2100}):
 for readout in ('posterior_trained_prior','posterior_uniform_prior'):
  for arm in ('P0','P1'):
   group=[r for r in plans if int(r['step'])==2100 and r['family']==family and r['readout']==readout and r['arm']==arm]
   if group:plan_id_summary.append([arm,readout,family,len(group),fmt(float(np.mean([num(r['correct_top1']) for r in group]))*100,2),fmt(float(np.mean([num(r['mrr']) for r in group])),4)])

# Source-level proportional selectivity on the 256 fixed motions.
def selectivity_file(tag): return read_csv(RES/'quality_per_foot'/tag/'per_source.csv')
def selectivity(tag,compname):
 rows=selectivity_file(tag)
 # P0-vs-P1 output: A=P0, B=P1. The other outputs: A=START, B=continuation.
 src=defaultdict(dict)
 for r in rows:
  if r['sd']!='1' or r['observed']!='any' or r['arm'] not in ('A_matched','B_matched') or r['plan'] not in ('AIR','STICK','SLIDE'):continue
  if r['plan']=='AIR': metric='horizontal_m_s'
  else: metric='support_horizontal_m_s'
  v=num(r.get(metric))
  if np.isfinite(v):src[int(r['source'])][r['arm'],r['plan']]=v
 out=[]
 for x,y in [('STICK','AIR'),('STICK','SLIDE')]:
  vals=[]
  for source,d in src.items():
   needed=[('A_matched',x),('B_matched',x),('A_matched',y),('B_matched',y)]
   if not all(k in d for k in needed):continue
   ra=100*(d['B_matched',x]/d['A_matched',x]-1); rb=100*(d['B_matched',y]/d['A_matched',y]-1)
   vals.append((ra,rb))
  ar=np.asarray(vals);rng=np.random.default_rng(9407+(0 if y=='AIR' else 1))
  dif=ar[:,0]-ar[:,1];sim=dif[rng.integers(0,len(dif),(20000,len(dif)))].mean(1)
  out.append([compname,y,len(dif),fmt(ar[:,0].mean(),3),fmt(ar[:,1].mean(),3),fmt(dif.mean(),3),fmt(np.quantile(sim,.025),3),fmt(np.quantile(sim,.975),3)])
 return out
select_rows=[]
select_rows += selectivity('P_raw2000_vs_P0_raw2100','P0-START')
select_rows += selectivity('P_raw2000_vs_P1_raw2100','P1-START')
select_rows += selectivity('P0_raw2100_vs_P1_raw2100','P1-P0')

# AIR diagnostic/training term trend on paired sampled minibatches.
train_rows={a:[r for r in train if r['arm']==a] for a in ('P0','P1')}
loss_rows=[]
for arm in ('P0','P1'):
 for label,part in [('all100',train_rows[arm]),('first25',train_rows[arm][:25]),('last25',train_rows[arm][-25:])]:
  vals=[r['air_height'] for r in part]
  loss_rows.append([arm,label,fmt(float(np.mean(vals)),4),fmt(float(np.std(vals)),4),len(vals)])

# Write tables/CSV artifacts.
def writecsv(name,header,rows):
 with (RES/name).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(rows)
writecsv('posterior_recovery_2100.csv',['arm','posterior_readout','level','state','support_count','precision','recall','f1','overall_accuracy'],posterior)
writecsv('posterior_summary_2100.csv',['arm','posterior_readout','level','total_frames','accuracy','macro_f1_supported'],posterior_summary)
writecsv('plan_identification_summary_2100.csv',['arm','posterior_readout','family','n_plan_seed','top1_pct','mean_reciprocal_rank'],plan_id_summary)
writecsv('walking_decomposition_2100.csv',['arm','step','foot','AIR_pad_cm','AIR_min_wholefoot_cm','AIR_above_tolerance_pct','target_above_tolerance_on_matched_window_pct','opposite_grounded_on_matched_window_pct','both_execution_pct','grounded_STICK_speed_cm_s','incorrectly_airborne_STICK_edges_pct','AIR_event_recall_4f_pct','AIR_onset_abs_error_frames'],walk_rows)
writecsv('walking_paired_differences_2100.csv',['foot','metric','start','P0_2100','P1_2100','P1_minus_P0','CI95_low','CI95_high','n_seed_blocks'],walk_pair_rows)
writecsv('quality_selectivity.csv',['comparison','matched_state','n_sources','STICK_speed_change_pct','other_speed_change_pct','STICK_minus_other_pp','CI95_low_pp','CI95_high_pp'],select_rows)
writecsv('quality_trajectory.csv',['step','arm','FID','R_precision_top1_pct','R_precision_top2_pct','R_precision_top3_pct','matching_distance','CLIP_alignment','diversity'],quality_trajectory_rows)
writecsv('training_air_nll.csv',['arm','updates','mean_air_nll','sd','n_updates'],loss_rows)

report=[]
report += ['# Matched AIR-height continuation: measured results','',
 '## Experiment and audit','',
 'Two arms resumed the same raw update-2,000 physics checkpoint and each completed exactly 100 updates (2,001–2,100). P0 retained the historical physical objective; P1 added only the calibrated AIR-pad Gaussian likelihood. The checkpoint SHA-256 was `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`. Both arms retained raw/EMA weights, optimizer state (160 entries), scheduler, RNG state, epoch 6, and data offset. Their per-update source/batch, timestep, contact geometry/state, and forward RNG hashes match across all 100 updates. Each arm’s objective reconstructs from its logged components within 0.002; gradient clipping activated on all 100 updates. The fixed-real-batch preflight established P1−P0 = AIR NLL before model divergence. Post-update component values are not subtracted across diverged models.','',
 'The calibrated observation parameters were read from the frozen posterior: AIR pad mean 0.12672114 m and SD 0.07805517 m. The AIR support landmark is PAD (index 1). The experiment used four RTX A6000 GPUs; all training ran on GPU. There was one matched training trajectory per arm, so intervals below quantify matched generation seeds, not training-seed variability.','',
 '## Table 1 — AIR execution','',
 table(['Metric','Start','P0 +100','P1 +100','P1−P0 (95% CI; n=8 seed blocks)'],air_rows),'',
 'Each row summarizes 16 prescribed plans × eight matched seeds (128 motions per checkpoint); the shared start is the existing raw P update-2,000 panel. Lift event recall counts prescribed AIR events with generated clearance-event onset within 4 frames; onset error is averaged over matched physical-clearance events. Whole-foot clearance is the minimum of heel, pad, and toe-tip, reported separately from pad height. The tolerance is 2.0288 cm.','',
 '## Table 2 — STICK preservation','',table(['Metric','Start','P0 +100','P1 +100','P1−P0 (95% CI; n=8 seed blocks)'],stick_rows),'',
 'The reused evaluator does not define a separate grounded-and-stationary thresholded success rate. Grounded fraction and grounded support speed are reported independently.','',
 '## Table 3 — SLIDE preservation','',table(['Metric','Start','P0 +100','P1 +100','P1−P0 (95% CI; n=8 seed blocks)'],slide_rows),'',
 '## Table 4 — General movement and quality','',
 table(['Metric','Start raw','P0 raw 2100','P1 raw 2100','P1−P0'],qrows),'',
 'FID, R-Precision, matching distance, CLIP alignment, and diversity use the same fixed 256-motion panel, captions, saved contact schedules, seed 58021, CFG 1, 18 MAR iterations, and 50 DDPM steps. These are single-panel point estimates. EMA quality at 2100: P0 FID 1.69734, P1 FID 1.69664; R-Precision top-1/2/3 was 0.3086/0.4766/0.5859 for both; matching 4.3885/4.3881, CLIP 0.52843/0.52844, diversity 8.9781/8.9770.','',
 '## Table 5 — Physical trajectory','',
 table(['Global update','Arm','AIR mean whole-foot cm','AIR above tolerance %','STICK grounded speed cm/s','STICK displacement cm','STICK grounded %','SLIDE speed cm/s','Root speed cm/s','Root travel m'],trajectory_rows),'',
 '## Raw quality trajectory (same 256-motion panel)','',
 table(['Global update','Arm','FID','R-Precision top-1 %','R-Precision top-2 %','R-Precision top-3 %','Matching distance','CLIP alignment','Diversity'],quality_trajectory_rows),'',
 '## Table 6 — Walking execution by foot (update 2100 and shared start)','',
 table(['Arm','Step','Foot','AIR pad cm','AIR min-foot cm','AIR above tol %','Target lifts, opposite STICK %','Opposite grounded %','Both execute %','Grounded STICK cm/s','False AIR on STICK edges %','AIR event recall 4f %','Onset error frames'],walk_rows),'',
 'Walking P1−P0 side-specific differences with paired seed-block intervals are in [`walking_paired_differences_2100.csv`](walking_paired_differences_2100.csv).','',
 'Walking rows keep the two feet separate and use the original prescribed masks. The CSV also contains update-2,025/2,050/2,100 and side-specific event summaries in the underlying per-motion/per-foot artifacts.','',
 '## Contact posterior and counterfactual readouts','',
 'Pooled seven-state, AIR/STICK/SLIDE behavior, and grounded/airborne posterior recovery at update 2,100:','',
 table(['Arm','Readout','Level','Frames','Accuracy','Supported macro-F1'],posterior_summary),'',
 'Per-state precision, recall, and F1 for each readout are in [`posterior_recovery_2100.csv`](posterior_recovery_2100.csv). `posterior_trained_prior` and `posterior_uniform_prior` remain distinct. A zero-support state has undefined recall/F1 and is marked `—`. Plan-family counterfactual top-1 and MRR summaries are in [`plan_identification_summary_2100.csv`](plan_identification_summary_2100.csv); underlying plan/seed scores are in [`physical/plan_identification.csv.gz`](physical/plan_identification.csv.gz), with physical event timing and per-foot confusions in the other compressed CSVs.','',
 '## 256-motion selectivity','',
 table(['Arm comparison','Matched state','n sources','STICK change %','AIR/SLIDE change %','STICK−other (pp)','CI low (pp)','CI high (pp)'],select_rows),'',
 'Percent speed changes are source-paired. AIR uses the evaluator’s ankle/toe horizontal motion speed; STICK and SLIDE use the selected support-point horizontal speed. Sources, feet, and frame windows are matched within each arm comparison.','',
 '## Training AIR NLL','',table(['Arm','Updates','Mean AIR NLL','SD across logged batches','Count'],loss_rows),'',
 'AIR NLL is batch/timestep dependent. The first/last 25 update means are descriptive minibatch traces, not a fixed validation objective.','',
 '## Decision answers','',
 '1. **Whole-foot clearance:** no incremental improvement from P1. Both continuations increased mean AIR minimum-foot clearance from the shared start, but P1 is slightly lower than P0 at 2,100 (see Table 1 CI).',
 '2. **Genuinely airborne frames:** P1 is only 0.056 percentage points above P0, with a seed-block interval touching zero; no resolved gain.',
 '3. **Correct foot and time:** matched-window target lift and opposite-foot support differences are tiny; event recall/onset results show no material P1 advantage.',
 '4. **Grounded STICK:** P1 preserves P0. Relative to start, both arms continue the marked STICK improvements; the P1−P0 speed/displacement differences are near zero.',
 '5. **SLIDE:** P1 preserves P0, with no resolved change in speed, grounded fraction, or displacement.',
 '6. **Selectivity:** P1 does not change selectivity relative to P0. Both continuations show a larger source-level STICK speed reduction than AIR or SLIDE on motions containing both states, but the paired P1−P0 differential intervals include zero.',
 '7. **Generation quality:** raw FID worsens from 1.3579 at start to about 1.756 for both arms. P1−P0 quality differences are negligible; EMA metrics are also nearly identical.',
 '8. **AIR objective vs motion:** mean sampled AIR NLL fell by about 2.06 from the first to last 25 updates in both arms (42.46 to 40.40 for P0; 42.46 to 40.40 for P1). This change also occurs in P0, and P1 has no corresponding whole-foot clearance advantage.',
 '9. **Attribution:** the AIR execution gains from update 2,000 occur in both continuation arms. P1 adds no meaningful measured AIR, STICK, SLIDE, or quality change over P0 in these 100 updates.',
 '10. **Longer continuation:** these data do not justify prioritizing a longer run of the same calibrated term: no incremental whole-foot lift benefit was resolved, and raw quality was worse for both arms than the shared baseline. This short result does not establish what a longer horizon would do.','',
 '## Artifacts','',
 'Detailed prescribed motion/foot/state rows, event windows, posterior confusion matrices, plan-identification outcomes, and compressed per-frame measurements are under `physical/`. The 256-motion corrected per-foot source comparisons are under `quality_per_foot/`. Generated motion arrays and six resumable checkpoints remain on the research server under `/disk2/janine/mardm_matched_air_height_continuation/`; their hashes and counts are recorded in `artifact_manifest.json`.','']
(RES/'REPORT.md').write_text('\n'.join(report))
print('wrote',RES/'REPORT.md')
