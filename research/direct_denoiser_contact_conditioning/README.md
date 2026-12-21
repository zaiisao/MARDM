# Direct diffusion contact conditioning

Run from the repository root with the MARDM Python environment and a visible CUDA device. The existing generator, AE, text encoder, Arm C posterior and prior remain frozen. The optional projection is enabled explicitly after loading the original checkpoint.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
P=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
D=research.direct_denoiser_contact_conditioning
$P -m "$D.panel"
$P -m "$D.run_prepare"
$P -m "$D.train"
$P -m "$D.parity"
$P -m "$D.evaluate" --step 0 --stage teacher
$P -m "$D.evaluate" --step 2000 --stage teacher
$P -m "$D.evaluate" --step 0 --stage native
$P -m "$D.evaluate" --step 2000 --stage native
$P -m "$D.feasible" --step 0
$P -m "$D.feasible" --step 2000
$P -m "$D.analyze"
$P -m "$D.plot"
$P -m "$D.render"
$P -m "$D.artifacts"
$P -m pytest -q research/direct_denoiser_contact_conditioning/test_contract.py
```

Use `CUDA_VISIBLE_DEVICES` to select an available physical GPU. The scripts address it as `cuda:0`. The historical paired motion cache and all checkpoint paths are recorded in the manifests. Results depend on the existing HumanML3D data, frozen checkpoints and historical paired cache. Preparation verifies the cached visible latents against the current AE and resamples the current Arm C posterior on official training sources only.

The feature order is foot, within-token frame, seven-state class. Padding is all zeros. Text CFG shares the supplied contact plan between conditional and unconditional branches. The native MAR contact pathway remains active. Training calls the base MARDM native MSE explicitly to avoid the PhysMARD NELBO override.
