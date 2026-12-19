"""Generate quantitative tables from the archived paired source statistics."""
import gzip,json
from pathlib import Path
D=Path(__file__).resolve().parent
def main():
 with gzip.open(D/'results/statistics.json.gz','rt') as f:s=json.load(f)
 means={(r['arm'],r['weights'],r['cfg'],r['condition'],r['metric']):r for r in s['means']}
 paired={(r['left'],r['right'],r['weights'],r['cfg'],r['condition'],r['metric']):r for r in s['paired']}
 def m(arm,cfg,cond,metric):
  return means.get((arm,'ema',cfg,cond,metric))
 def fmt(x):
  return '—' if x is None else f"{x:.3g}"
 def value(r):return fmt(r['mean']) if r else '—'
 def effect(r):
  if not r:return '—'
  return f"{r['mean']:.3g} [{r['ci95'][0]:.3g}, {r['ci95'][1]:.3g}], n={r['n']}"
 metrics=('stick_cm_s','episode_displacement_cm','drift_cm_s','root_travel_m','swing_speed_m_s',
          'slide_speed_m_s','penetration_m','contact_timing_s','clip_cosine')
 out=['## Native generation results','',
      'EMA weights, source-averaged over two matched generation draws. Missing entries have no eligible transitions. '
      'The compressed tables contain raw weights, all metrics, denominators and confidence intervals.','',
      '| Plan | CFG | Arm | Stick cm/s | Episode cm | Drift cm/s | Root m | Swing m/s | Slide m/s | Penetration m | Timing s | CLIP |',
      '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for cond in ('recorded','text','manual','manual_shifted'):
  for cfg in (1.,4.5):
   for arm in ('P0','A','B','C','D'):
    out.append('| '+' | '.join([cond,str(cfg),arm]+[value(m(arm,cfg,cond,k)) for k in metrics])+' |')
 out+=['','## Paired effects','',
       'Differences are C minus the indicated comparator. Intervals are 95% paired source bootstrap intervals. '
       'A negative speed, drift or penetration difference favors C.','',
       '| Plan | CFG | Comparator | Stick cm/s | Episode cm | Root m | Swing m/s | Slide m/s | Penetration m | CLIP |',
       '|---|---:|---|---|---|---|---|---|---|---|']
 for cond in ('recorded','text','manual'):
  for cfg in (1.,4.5):
   for right in ('B','D','A'):
    vals=[effect(paired.get(('C',right,'ema',cfg,cond,k))) for k in
          ('stick_cm_s','episode_displacement_cm','root_travel_m','swing_speed_m_s','slide_speed_m_s','penetration_m','clip_cosine')]
    out.append('| '+' | '.join([cond,str(cfg),right]+vals)+' |')
 out+=['','## Movement warning screen','',
       'The provisional warning is a reduction exceeding 10% relative to A. '
       'These percentages use paired source means and are descriptive. '
       'Absolute paired intervals are in the preceding table and the complete statistics.','',
       '| Plan | CFG | C vs A root | C vs A swing | C vs A slide | C vs A whole-body speed |',
       '|---|---:|---:|---:|---:|---:|']
 for cond in ('recorded','text','manual','manual_shifted'):
  for cfg in (1.,4.5):
   vals=[]
   for k in ('root_travel_m','swing_speed_m_s','slide_speed_m_s','whole_body_speed_m_s'):
    r=paired.get(('C','A','ema',cfg,cond,k))
    v=r.get('relative_change') if r else None
    vals.append('—' if v is None else f'{100*v:+.1f}%'+(' ⚠' if v<-.10 else ''))
   out.append('| '+' | '.join([cond,str(cfg)]+vals)+' |')
 out+=['','## Contact-plan response','',
       'Agreement advantage compares the generated motion against its requested manual plan and its phase-shifted alternative. '
       'Timing advantage is alternative timing error minus requested timing error. '
       'Constant standing and sliding plans are no-ops under shifting.','',
       '| Arm | CFG | Manual agreement advantage | Shifted agreement advantage | Manual timing advantage s | Shifted timing advantage s |',
       '|---|---:|---:|---:|---:|---:|']
 for arm in ('P0','A','B','C','D'):
  for cfg in (1.,4.5):
   vals=[value(m(arm,cfg,c,k)) for k in ('plan_agreement_advantage','plan_timing_advantage') for c in ('manual','manual_shifted')]
   out.append('| '+' | '.join([arm,str(cfg)]+vals)+' |')
 (D/'results'/'quantitative_tables.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':main()
