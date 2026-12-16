# PhysMARD clean implementation

This branch adds the validated contact posterior and contact-conditioned generator to MARDM, then composes the Scheme 1 physical and joint objectives. It preserves the original MARDM/AE and DiffMLPs pathways; it does not claim to eliminate foot sliding, jitter, or movement suppression.

## Components

- `models/foot_contact/`: anatomical foot geometry, physical likelihood, geometry posterior/population, seven-state Markov chain, posterior inference, deployment prior, and standalone P3 fit.
- `models/contact_conditioning.py` and `models/MARDM.py`: P0 geometry/contact tokens and MAR cross-attention.
- `models/PhysMARD.py`, `models/pidm_ddim.py`, `models/joint_objective.py`: differentiable Eq. 51 physical likelihood, PIDM DDIM clean estimate, and J0–J3 composition.
- `train_MARDM.py`: original MARDM and P0 contact-conditioned native training.
- `train_physmard.py`: shared J0–J3 training entry point.
- `sample.py`: original generation plus explicit or text-sampled contact plans.

## Training

Run from the repository root with the existing MARDM environment. Paths are supplied by the caller; no server paths are embedded in model code.

Original MARDM:

```bash
python train_MARDM.py --name MARDM --dataset_name t2m --dataset_dir ./datasets --checkpoints_dir ./checkpoints
```

Fit the standalone contact posterior (P3 adaptation, `omega_weak=0`):

```bash
python -m models.foot_contact.training.train --dataset-root ./datasets/HumanML3D --run-dir ./runs/p3 --device cuda:0 --weak-path-weight 0
```

P0 native contact conditioning, initialized from a compatible MARDM checkpoint:

```bash
python train_MARDM.py --name P0 --model MARDM-DDPM-XL --dataset_name t2m --dataset_dir ./datasets --checkpoints_dir ./checkpoints --contact-conditioning --contact-attention-mode aligned_local --prediction xstart --p3-checkpoint /path/to/p3.pt --init-checkpoint /path/to/mardm.tar
```

Joint physics training. Select `J0`, `J1`, `J2`, or `J3`; their objectives are A, A+B, A−C+D, and A+B−C+D:

```bash
python train_physmard.py --arm J3 --dataset-dir ./datasets --base-checkpoint /path/to/mardm_base.tar --p0-checkpoint /path/to/p0.pt --p3-checkpoint /path/to/p3.pt --ae-checkpoint /path/to/AE/latest.tar --output ./runs/J3 --device cuda:0
```

`configs/physmard_j0.json` through `physmard_j3.json` record objective names and path slots. The trainer saves `latest.pt`; set `--updates` and `--batch-size` to control a run. Training requires CUDA and fails instead of silently falling back to CPU.

## Generation

With a supplied contact plan JSON containing `geometry: [[...12 values...], ...]` and `contact_states: [[[...frames...], [...frames...]], ...]`:

```bash
python sample.py --name PhysMARD --model MARDM-DDPM-XL --contact-conditioning --joint-checkpoint /path/to/joint.pt --base-checkpoint /path/to/mardm_base.tar --p0-checkpoint /path/to/p0.pt --contact-plan ./plan.json --text_prompt "a person walks forward" --motion_length 120 --cfg 4.5
```

Alternatively provide `--p3-checkpoint` and `--deployment-prior` instead of `--contact-plan` to sample geometry and plans from text. For a joint checkpoint containing a trained posterior, its geometry population and contact prior are used. Otherwise, the posterior's internal text-conditioned prior remains reserved for posterior inference and text-only deployment uses the separately distilled prior.

For the original MARDM path, omit `--contact-conditioning` and use its regular `latest.tar` checkpoint. CFG and temperature retain the original sampler semantics.

## Checkpoints and configs

`configs/physmard_checkpoint_manifest.json` records the local J3 checkpoint, exact SHA-256, and P0/base/P3/AE dependencies. Checkpoint binaries remain outside Git. Existing P0 and P3 fingerprints are recorded in their corresponding config files. The J3 file stores trained raw/EMA deltas and posterior state; it requires the listed initializers to reconstruct the full model.

## Limits

- P3 is the label-free anatomically anchored adaptation; it is not an exact weak-supervised Eq. 86 implementation.
- GeometryEncoder's one-frame velocity feature is empty and errors, matching the reference.
- The posterior likelihood preserves the reference rule that counts any non-air self-transition as sticking, including sliding self-transitions. The generated-motion Eq. 51 likelihood instead marks only states 1, 3, and 5 as sticking.
- The manuscript does not set a numeric KL floor; this implementation uses the campaign's 0.1 nat per foot.
- GPU end-to-end smoke was unavailable in the current container because the NVIDIA driver/device is not visible. Focused CPU parity and mocked decoder-gradient checks are recorded in `IMPLEMENTATION_AUDIT.md`.

## Source versions

- Contact geometry/posterior and P0 conditioning: PhysMARD `d73fa6f8a5e02d381a1ba758a462132763aace31`.
- Scheme 1 physics and J0–J3: PhysMARD `81f79751c82727d753ac532c9cec7a2c4c0ce9f9`.
- PIDM DDIM helper: PhysicsInformedDiffusionModels `733aeb0fe8e56f8d1b3aaf9ff24f340438c20d9a`.
