"""Aggregate the paired transition sensitivity JSONL into a compact summary."""
import json
from pathlib import Path

import numpy as np

source=Path('audit/results/transition_per_motion.jsonl')
rows=[json.loads(s) for s in source.read_text().splitlines()]
summary={'motion_count':len(rows),'split':'HumanML3D test.txt',
 'old_state_occupancy_mean':np.mean([r['old_state_occupancy'] for r in rows],0).tolist(),
 'new_state_occupancy_mean':np.mean([r['new_state_occupancy'] for r in rows],0).tolist(),
 'old_transition_occupancy_mean_7x7':np.mean([r['old_transition_occupancy'] for r in rows],0).reshape(7,7).tolist(),
 'new_transition_occupancy_mean_7x7':np.mean([r['new_transition_occupancy'] for r in rows],0).reshape(7,7).tolist(),
 'max_abs_transition_occupancy_change':float(np.abs(np.mean([r['new_transition_occupancy'] for r in rows],0)-np.mean([r['old_transition_occupancy'] for r in rows],0)).max()),
 'old_entropy_mean_nats':float(np.mean([r['old_entropy_nats'] for r in rows])),
 'new_entropy_mean_nats':float(np.mean([r['new_entropy_nats'] for r in rows])),
 'marginal_mean_abs_change':float(np.mean([r['marginal_mean_abs_change'] for r in rows])),
 'path_disagreement_mean_fraction':float(np.mean([r['sampled_path_disagreement'] for r in rows])),
 'mean_log_partition_delta':float(np.mean([r['log_partition_delta'] for r in rows])),
 'old_sliding_runs_per_motion':float(np.mean([r['path_sliding_runs_old'] for r in rows])),
 'new_sliding_runs_per_motion':float(np.mean([r['path_sliding_runs_new'] for r in rows])),
 'old_sliding_runs_per_foot_minute':float(sum(r['path_sliding_runs_old'] for r in rows)/(sum(r['frames']*2 for r in rows)/20/60)),
 'new_sliding_runs_per_foot_minute':float(sum(r['path_sliding_runs_new'] for r in rows)/(sum(r['frames']*2 for r in rows)/20/60)),
 'old_mean_sliding_episode_frames':float(np.mean([r['path_mean_sliding_episode_frames_old'] for r in rows])),
 'new_mean_sliding_episode_frames':float(np.mean([r['path_mean_sliding_episode_frames_new'] for r in rows])),
 'old_mean_sliding_episode_seconds':float(np.mean([r['path_mean_sliding_episode_frames_old'] for r in rows])/20),
 'new_mean_sliding_episode_seconds':float(np.mean([r['path_mean_sliding_episode_frames_new'] for r in rows])/20),
 'speed_stratified_region_mass':{},'state_observation_quantiles':{},
 'contact_annotation_caveat':'No independent contact labels found in the selected HumanML3D test assets; heuristic states are not treated as truth.'}
for region in ('flat','forefoot','toe_tip'):
 summary['speed_stratified_region_mass'][region]={}
 for speed in ('slow','moderate','fast'):
  summary['speed_stratified_region_mass'][region][speed]={key:float(np.mean([r['speed_stratified_region_mass'][region][speed][key] for r in rows])) for key in ('old_region_posterior_mass_fraction','new_region_posterior_mass_fraction')}
for state in map(str,range(7)):
 summary['state_observation_quantiles'][state]={}
 for modality in ('speed','height','pitch'):
  for version in ('old','new'):
   vals=np.mean([r['state_observations'][state][f'{version}_{modality}_p10_p50_p90_'+{'speed':'mps','height':'m','pitch':'rad'}[modality]] for r in rows],0)
   summary['state_observation_quantiles'][state][f'{version}_{modality}_p10_p50_p90']=[float(x) for x in vals]
Path('audit/results/transition_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
