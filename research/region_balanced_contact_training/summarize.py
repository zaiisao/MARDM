"""Summarize recorded matched results without re-running inference."""
import json
from pathlib import Path
import numpy as np
P=Path(__file__).parent
SEEDS=(3407,3408,3409)

def main():
    pressure=json.loads((P/'pressure_results.json').read_text())
    prior=json.loads((P/'prior_results.json').read_text())
    post=json.loads((P/'posterior_comparison.json').read_text())
    synth=json.loads((P/'synthetic_results.json').read_text())
    prompts=json.loads((P/'prompt_results.json').read_text())
    out={}
    for arm in 'ABC':
        out[arm]={'pressure':{},'prior':{},'synthetic':{}}
        for p in ('uniform7','region_uniform'):
            ms=[pressure[str(s)][arm+'_'+p]['level']['metrics'] for s in SEEDS]
            keys=('regional_macro_f1','binary_f1','balanced_accuracy','brier','nll','precision','recall',
                  'compatible_mass','entropy','stick_fraction','slide_fraction')
            out[arm]['pressure'][p]={k:float(np.mean([m[k] for m in ms])) for k in keys}
            out[arm]['pressure'][p]['paired_regional_vs_A_uniform7']={
                str(s):pressure[str(s)][arm+'_'+p]['level']['paired_vs_A_uniform7']['regional_macro_f1'] for s in SEEDS}
        for stage in (1,2):
            ps=[prior[f'{arm}_stage{stage}_{s}'] for s in SEEDS]
            qs=[post[f'{arm}{stage}_{s}'] for s in SEEDS]
            keys=('reference_initial_kl','reference_transition_kl','reference_sequence_kl',
              'reference_marginal_kl','reference_reverse_marginal_kl','reference_reverse_sequence_kl',
              'own_sequence_kl','text_advantage','prior_switch','reference_switch','prior_ground',
              'reference_ground','prior_duration_median','reference_duration_median')
            out[arm]['prior'][str(stage)]={k:float(np.mean([v[k] for v in ps])) for k in keys}
            for k in ('bilateral_prior','bilateral_reference','prior_state','reference_state'):
                out[arm]['prior'][str(stage)][k]=np.mean([v[k] for v in ps],0).tolist()
            out[arm]['prior'][str(stage)]['posterior']={k:np.mean([v[k] for v in qs],0).tolist()
                for k in ('ground','switch','entropy','reference_to_own_kl','occupancy')}
        for noise in ('0.0','0.005'):
            out[arm]['synthetic'][noise]={k:float(np.mean([synth[f'{arm}_{s}'][noise][k] for s in SEEDS]))
              for k in ('accuracy','grounded_accuracy','stick_slide_accuracy_given_grounded_prediction',
                        'grounded_prediction_rate_on_ground')}
        out[arm]['prompts']={}
        for prompt in prompts[f'{arm}_{SEEDS[0]}']:
            vals=[prompts[f'{arm}_{s}'][prompt] for s in SEEDS]
            out[arm]['prompts'][prompt]={k:np.mean([v[k] for v in vals],0).tolist() for k in vals[0]}
    (P/'SUMMARY.json').write_text(json.dumps(out,indent=2)+'\n')
    with (P/'REPORT.md').open('w') as f:
        f.write("""# Region-balanced contact training

## Outcome

Neither balanced initialization nor factorized coordinates passed the full
promotion criteria. Both retained nearly the same independent pressure-region
scores as A, and improved correct-caption advantage against a common reference
after distillation. Both worsened sequence KL to that common reference.
Their own-posterior agreement is not evidence of improved prediction.
The baseline remains the recommended configuration. No MARDM training or
integration was performed.

## Design

All arms use Config C deterministic SMPL means, the original nine-parameter
physical observation likelihood and exact seven-state chain. The same 512
HumanML3D training motions, three seeds (3407–3409), 400 joint unsupervised
updates and 150 frozen-posterior distillation updates are used. Stage I uses
negative log partition per foot, AdamW at 0.001, batch 16 and gradient clipping
at 5. Stage II uses exact marginal cross entropy, Adam at 0.0005, batch 16
and clipping at 1. The 128 validation motions are source-disjoint from the
selected training motions after mirror canonicalization.

A is the original categorical prior. B initializes each row to equal regional
mass and then learns freely. C uses regional and within-region logits with
the same seven outputs. All arms share backbone initialization and random
minibatch streams. See [FORMULATION.md](FORMULATION.md) for normalization and
the reparameterization argument. A retains the original random heads, while
B/C start with zero head weights. A pilot with unmatched C backbone
initialization was archived and excluded; the final C was rerun with matched
backbone weights.

## Independent pressure evaluation

Level-ground S8–S10, means across three seeds. Uniform-state and region-uniform
priors are diagnostics using the learned likelihood. UnderPressure has no
captions, so neither is a learned text-prior evaluation. The subject partitions
are preserved and no pressure labels enter training or parameter selection.

| Arm / diagnostic | Regional F1 | Loading F1 | Balanced accuracy | Brier | NLL |
|---|---:|---:|---:|---:|---:|
""")
        for arm in 'ABC':
            for p in ('uniform7','region_uniform'):
                m=out[arm]['pressure'][p]
                f.write(f"| {arm} / {p} | {m['regional_macro_f1']:.4f} | {m['binary_f1']:.4f} | {m['balanced_accuracy']:.4f} | {m['brier']:.4f} | {m['nll']:.4f} |\n")
        f.write("""
B and C do not improve the uniform-state diagnostic. Region balancing at
evaluation improves all arms, but is not evidence that a learned prior
should enforce equal mass. The pressure labels identify loading and three
regions, not seven-state sticking/sliding truth. The per-seed paired intervals,
subject confusion matrices, timing errors, occupancy and transitions are in
[pressure_results.json](pressure_results.json). Stairs are reported separately.

The retarget maps Xsens Y-up coordinates using subject leg lengths and
HumanML3D target foot lengths, retaining the source ground origin without
framewise floor subtraction. [retarget_manifest.json](retarget_manifest.json)
records the scales. This is a foot-level retarget, with a common zero-plane
assumption on level ground. It does not recover independent anatomical
ground truth or model local stair elevations.

## Caption-conditioned prior

Means over held-out HumanML3D feet and three seeds after distillation.
The common reference is A Stage I for the same seed. KL is in nats per frame
except initial and transition contributions, which are nats per sequence.
Positive text advantage means lower cross entropy with the correct caption.

| Arm | Common KL(q‖p) | Initial KL | Transition KL | Own KL(q‖p) | Text advantage |
|---|---:|---:|---:|---:|---:|
""")
        for arm in 'ABC':
            m=out[arm]['prior']['2']
            f.write(f"| {arm} | {m['reference_sequence_kl']:.3f} | {m['reference_initial_kl']:.3f} | {m['reference_transition_kl']:.3f} | {m['own_sequence_kl']:.3f} | {m['text_advantage']:.3f} |\n")
        f.write("""
B/C improve caption discrimination, with C strongest on this measure.
Neither improves agreement with the common posterior. Their slightly lower
own KL is not sufficient for promotion. The reference favors A by design,
so it is not independent truth. [prior_results.json](prior_results.json)
includes both KL directions, marginal divergence, sequence decomposition,
sampled state/transition frequencies, bilateral coordination and duration
quantiles. [posterior_comparison.json](posterior_comparison.json) compares
posterior occupancy, entropy, switching and KL against A. There is no clear
global posterior collapse in grounded occupancy, though C changes the
posterior and source-level differences remain.

The sampled prior and posterior can match average switching while differing
in episode duration and bilateral coordination. These are model-relative
plausibility checks, not independently annotated sequence correctness.
[prompt_results.json](prompt_results.json) contains matched random samples
for standing, walking, stopping, jumping/landing and unilateral prompts.
The left/right prompts show weak laterality discrimination. Early/late
grounding responses are reported rather than interpreted as validated
execution of the instructions.

## Synthetic sanity

| Arm | Clean accuracy | 5 mm noise accuracy | Clean grounded accuracy | Clean stick/slide accuracy on grounded predictions |
|---|---:|---:|---:|---:|
""")
        for arm in 'ABC':
            m=out[arm]['synthetic']
            f.write(f"| {arm} | {m['0.0']['accuracy']:.3f} | {m['0.005']['accuracy']:.3f} | {m['0.0']['grounded_accuracy']:.3f} | {m['0.0']['stick_slide_accuracy_given_grounded_prediction']:.3f} |\n")
        f.write("""
Fixtures derive support angles and align active points using the actual SMPL
geometry, with nonpenetration checked. Transition boundaries are excluded.
Neighboring support regions can be confused even when grounding is correct.
The synthetic prior receives a fixed zero text embedding, so these results
do not establish prompt-conditioned behavior. Confusion matrices and
conditional denominators are retained in [synthetic_results.json](synthetic_results.json).

## Reproduction and artifacts

[SUMMARY.json](SUMMARY.json) contains aggregate metrics. The compressed
pressure and prior cases retain per-window or per-foot evidence.
[training_manifest.json](training_manifest.json) records source IDs,
checkpoint hashes, logs and configurations. The 18 Stage I/II checkpoints
are stored under `/disk3/jaehoon/region_balanced_contact_20261221/`.
The excluded initialization pilot is in its `pre_matched_init/` subdirectory.
No production model was changed.

Run from the repository root in the MARDM environment with a CUDA GPU.

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
python -m pytest -q research/region_balanced_contact_training/test_prior.py
python -m research.region_balanced_contact_training.train
python -m research.region_balanced_contact_training.retarget
python -m research.region_balanced_contact_training.eval_pressure
python -m research.region_balanced_contact_training.eval_prior
python -m research.region_balanced_contact_training.synthetic
python -m research.region_balanced_contact_training.posterior_compare
python -m research.region_balanced_contact_training.manifest
python -m research.region_balanced_contact_training.summarize
```

Training resumes by reusing existing stage checkpoints. To reproduce from
scratch, use a fresh output directory by changing `STORE` in `train.py`.
No diffusion integration was attempted.
""")
    paired=json.loads((P/'paired_prior_results.json').read_text())
    with (P/'REPORT.md').open('a') as f:
        f.write("\n## Paired prior uncertainty\n\n")
        f.write("After distillation, paired differences versus A use 2,000 source bootstrap draws, averaging seeds within each source.\n\n")
        for arm in 'BC':
            r=paired[arm+'_minus_A_stage2']
            for k in ('reference_sequence_kl','text_advantage'):
                v=r[k];lo,hi=v['ci95']
                f.write(f"- {arm} − A, {k}: {v['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] nats/frame.\n")
        f.write("\nThe intervals condition on three fitted seeds. Seed 3407 accounts for much of the aggregate caption gain and common-reference KL regression. See [paired_prior_results.json](paired_prior_results.json) for individual seed differences.\n")
if __name__=='__main__':main()
