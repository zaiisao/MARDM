# Direct-only contact conditioning

This is a frozen zero-shot ablation of the step-2,000 dual-pathway checkpoint. The MAR contact cross-attention residual is bypassed. Geometry cross-attention, text, positions, and motion context are unchanged. The ordered 56-dimensional contact features still enter the trained diffusion projection.

Run from the repository root using the MARDM environment and a visible GPU.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
P=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
D=research.direct_only_contact_conditioning
$P -m "$D.run" --stage invariance
$P -m "$D.run" --stage teacher
$P -m "$D.run" --stage native
$P -m "$D.analyze"
```

The panel, sampling seeds, CFG=1, 18 MAR steps, posterior paths, and metric definitions match the saved dual-pathway evaluation. The script writes generated arrays to `/disk1/jaehoon/direct_only_contact_20261222`. The original checkpoint is read from `/disk1/jaehoon/direct_denoiser_contact_20261221/projection_02000.pt` on top of the original step-10,000 EMA. No parameters are updated.

Paired intervals use 2,000 source bootstrap draws. The analysis checks equality of reference motions, lengths and contact plans in the saved generated arrays. Contact-event scores use geometric grounding proxies and model-inferred plans. Unrelated-joint velocity metrics use root-relative motion at 20 Hz, excluding root, ankles and toes. Upper-body metrics use the spine, head and arms.
