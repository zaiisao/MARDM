#!/usr/bin/env python3
"""Run restored independent B6/geometric and text-motion metrics on fixed arrays."""
import gzip, importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
HIST=ROOT/'research/historical-physical-evaluation'
OUT=HERE/'results'
ARRAYS=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated')
VERIFIED_ARRAYS=Path('/disk4/jaehoon/physmard_verified_20261217/generated')
ENDPOINT=Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
FATCAT=Path('/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f')
TEACHER=Path('/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance')
UI_PATH=Path('/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
B6_PATH=Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
ARMS=['recorded_validation_reference','AE_reconstruction','Original_released','xstart_48k_ema',
      'Corrected_P0_EMA','Corrected_J3_EMA','Verified_P0_EMA','Verified_J3_EMA']

def main():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; do not substitute CPU for B6 inference')
    torch.cuda.set_device(0); torch.set_num_threads(4); device=torch.device('cuda:0')
    sys.path.insert(0,str(ENDPOINT)); sys.path.extend((str(FATCAT),str(TEACHER)))
    import experiments.from_scratch.scripts.run_mar_cfg_ablation as mar
    mar.DEVICE=device
    causal_spec=importlib.util.spec_from_file_location('historical_cfg_metrics',HIST/'evaluate_cfg_causal_interventions.py')
    causal=importlib.util.module_from_spec(causal_spec);causal_spec.loader.exec_module(causal)
    from original_raw_B6_source.inference import load_model as load_b6
    ev,glove=mar.get_evaluator(device)
    spec=importlib.util.spec_from_file_location('cfg_intervention_ui',UI_PATH)
    ui=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ui;spec.loader.exec_module(ui)
    b6=load_b6(str(device),checkpoint=str(B6_PATH)).eval();b6.requires_grad_(False)
    ui_cfg=ui.Config(name='historical_physical_evaluation',arm='unrestricted')
    panel_doc=json.loads((HIST/'dev_panel_256.json').read_text())
    rows=sorted(panel_doc['items'],key=lambda x:int(x['panel_index']))
    expected_seeds=np.asarray([r['paired_generation_seed'] for r in rows],dtype=np.int64)
    generation_protocol=json.loads((HIST/'results'/'generation_manifest.json').read_text())['panel_seed_protocol']
    ref=np.load(ARRAYS/'validation_reference_panel_256.npz',allow_pickle=False)
    eval_mean=np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
    eval_std=np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    real=ref['normalized_motions'].astype(np.float32)
    ref_emb=mar.embeddings(real,rows,ev,glove)[1]
    report={'panel_sha256':__import__('hashlib').sha256((HIST/'dev_panel_256.json').read_bytes()).hexdigest(),
      'panel_n':len(rows),'device':torch.cuda.get_device_name(device),'models':{},
      'metric_sources':{'B6_contact_and_episode_metrics':'historical run_mar_cfg_ablation.per_motion_physics using frozen B6 posterior','geometry_independent_metrics':'historical cancellation_and_geometry with geometric near-floor tests','semantic':'HumanML3D text-motion evaluator R-precision, matching, FID, diversity, CLIP alignment'},
      'b6_metrics_separate_from_geometry':True}
    per_motion_by_arm={}
    for arm in ARMS:
        path=(ARRAYS/'validation_reference_panel_256.npz' if arm=='recorded_validation_reference'
              else VERIFIED_ARRAYS/arm/'generated_dev_panel_256.npz')
        z=np.load(path,allow_pickle=False)
        norm=z['normalized_motions'].astype(np.float32)
        panel_fields=('lengths','captions','motion_ids','categories','panel_indices')
        mismatched=[key for key in panel_fields if key not in z or key not in ref or not np.array_equal(z[key],ref[key])]
        if 'paired_generation_seeds' in z and not np.array_equal(z['paired_generation_seeds'], expected_seeds):
            mismatched.append('paired_generation_seeds')
        if mismatched:
            raise ValueError(f'panel alignment mismatch for {arm}: {mismatched}')
        if 'paired_generation_seeds' not in z and arm != 'recorded_validation_reference' and 'paired_generation_seed' not in generation_protocol:
            raise ValueError(f'no paired-seed field or manifest provenance for {arm}')
        physical=norm*eval_std[None,None]+eval_mean[None,None]
        physical_rows=mar.per_motion_physics(physical,rows,b6,ui,ui_cfg)
        per_motion_by_arm[arm]=physical_rows
        geometric=causal.cancellation_and_geometry(physical,rows,mar)
        for a,b in zip(physical_rows,geometric): a.update(b)
        sem=mar.semantic_metrics(norm,rows,ref_emb,ev,glove,seed=730000)
        for i,row in enumerate(physical_rows):
            row['text_motion_quality']={'r_precision_top1_top2_top3':sem['per_motion']['r_precision_top1_top2_top3'][i],
                'matching_distance':sem['per_motion']['matching_distance'][i],
                'clip_alignment':sem['per_motion']['clip_alignment'][i]}
        bycat={}
        for cat in sorted({r['category'] for r in rows}):
            entries=[x for x in physical_rows if x['category']==cat]
            bycat[cat]={'n':len(entries),'means':_numeric_mean(entries)}
        numeric=_numeric_mean(physical_rows)
        report['models'][arm]={'source_array':str(path),
          'paired_seed_provenance':('archive field verified against fixed panel' if 'paired_generation_seeds' in z else ('not applicable to recorded reference' if arm == 'recorded_validation_reference' else generation_protocol)),
          'per_motion_results_file':f'{arm}_per_motion.json',
          'b6_contact_and_episode_summary':{k:v for k,v in numeric.items() if k.startswith(('phase8d.','b6.','grounded_geometry.','contact_episode','contact_fragmentation','contact_low_frequency','contact_high_frequency','long_contact_'))},
          'motion_dynamics_summary':{k:v for k,v in numeric.items() if k.startswith(('root_speed_','swing_foot_','joint_speed_','joint_acceleration_','bone_length_','airborne_','all_grounded_'))},
          'geometric_summary':{k:v for k,v in numeric.items() if k.startswith(('geometry_near_ground_speed_mps','root_net_displacement_m','motion_amplitude_m','root_foot_cancellation','near_ground_penetration_fraction','near_plane.'))},
          'caption_strata':bycat,'text_motion_quality':sem}
        OUT.mkdir(parents=True, exist_ok=True)
        out=OUT/f'{arm}_per_motion.json'
        out.write_text(json.dumps({'model':arm,'per_motion':physical_rows},indent=2,allow_nan=False)+'\n')
        print('evaluated',arm,flush=True)
    report['paired_differences']={}
    pairs=[('Corrected_P0_EMA','Original_released'),('Corrected_J3_EMA','xstart_48k_ema'),
           ('Corrected_J3_EMA','Corrected_P0_EMA'),
           ('Corrected_J3_EMA','Original_released'),
           ('Verified_P0_EMA','Corrected_P0_EMA'),('Verified_P0_EMA','Original_released'),
           ('Verified_P0_EMA','xstart_48k_ema'),('Verified_J3_EMA','Corrected_J3_EMA'),
           ('Verified_J3_EMA','Verified_P0_EMA'),('Verified_J3_EMA','Original_released'),
           ('Verified_J3_EMA','xstart_48k_ema'),
           ('Original_released','recorded_validation_reference'),('AE_reconstruction','recorded_validation_reference')]
    for left,right in pairs:
        lrows=per_motion_by_arm[left];rrows=per_motion_by_arm[right]
        delta_rows=[]; values={}; value_ids={}
        for lr,rr in zip(lrows,rrows):
            lf=_flatten_scalars(lr);rf=_flatten_scalars(rr)
            common=sorted(set(lf)&set(rf));diff={k:lf[k]-rf[k] for k in common}
            for k,v in diff.items():
                values.setdefault(k,[]).append(v);value_ids.setdefault(k,[]).append(lr['motion_id'])
            delta_rows.append({'panel_index':lr['panel_index'],'motion_id':lr['motion_id'],'category':lr['category'],'left_minus_right':diff})
        report['paired_differences'][f'{left}_minus_{right}']={'per_motion':delta_rows,
          'means':{k:{'n':len(v),'mean':float(np.mean(v)),'median':float(np.median(v)),
                    'bootstrap_95_ci':_paired_cluster_bootstrap_ci(v, value_ids[k], seed=8128)} for k,v in values.items()}}
    (OUT/'evaluation_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

def _numeric_mean(rows):
    out={}
    def visit(obj,prefix):
        if isinstance(obj,dict):
            for k,v in obj.items(): visit(v,f'{prefix}.{k}' if prefix else str(k))
        elif isinstance(obj,(int,float,np.number)) and np.isfinite(obj): out.setdefault(prefix,[]).append(float(obj))
    for row in rows: visit(row,'')
    return {k:{'n':len(v),'mean':float(np.mean(v))} for k,v in out.items()}

def _flatten_scalars(obj,prefix=''):
    out={}
    if isinstance(obj,dict):
        for k,v in obj.items(): out.update(_flatten_scalars(v,f'{prefix}.{k}' if prefix else str(k)))
    elif isinstance(obj,(int,float,np.number)) and np.isfinite(obj): out[prefix]=float(obj)
    return out

def _paired_cluster_bootstrap_ci(values, motion_ids, seed=8128, reps=2000):
    a=np.asarray(values,dtype=np.float64); ids=np.asarray(motion_ids)
    if not len(a): return [float('nan'),float('nan')]
    clusters=np.unique(ids)
    rng=np.random.default_rng(seed)
    if len(clusters)==len(ids):
        # This panel has one row per source motion; vectorized draws are the
        # same seeded sequence as the row-wise bootstrap below.
        ordered=a[np.argsort(ids)]
        chosen=rng.integers(0,len(clusters),size=(reps,len(clusters)))
        means=ordered[chosen].mean(axis=1)
    else:
        rows=[np.flatnonzero(ids==key) for key in clusters]
        means=np.empty(reps)
        for i in range(reps):
            chosen=rng.integers(0,len(rows),size=len(rows))
            sample=np.concatenate([a[rows[j]] for j in chosen])
            means[i]=sample.mean()
    return [float(np.quantile(means,.025)),float(np.quantile(means,.975))]


if __name__=='__main__':
    main()
