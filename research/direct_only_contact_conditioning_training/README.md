# Direct-only contact conditioning training

The original zero-initialized diffusion projection is trained with MAR contact attention bypassed. Geometry attention remains active. The original step-10,000 EMA and all other model weights stay frozen.

The original native MSE and paired-difference objective, data cache, sample schedule, optimizer and budget are reused. The original calibrated coefficient is held fixed to isolate the pathway change. Calibration batches are replayed to preserve the random stream and record the direct-only gradient scale.

Run from the repository root in the MARDM environment. Select an available GPU through `CUDA_VISIBLE_DEVICES`.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
P=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
D=research.direct_only_contact_conditioning_training
$P -m "$D.train"
$P -m "$D.order"
$P -m "$D.reference_joints"
$P -m "$D.evaluate" --stage invariance
for s in 0 100 500 1000 2000; do
  $P -m "$D.evaluate" --stage teacher --step "$s"
done
for s in 1000 2000; do
  $P -m "$D.evaluate" --stage native --step "$s"
done
$P -m "$D.analyze"
$P -m "$D.plot"
$P -m "$D.artifacts"
```

A is the original MAR-only model, B the trained dual pathway, C the zero-shot removal of MAR contact attention from B, and D the newly trained direct-only model. A–C metrics are reused from the previous reports. MAR-only joint arrays were regenerated using the original streams and checked against the saved first three batches. The 48-source panel, CFG=1, 18 MAR steps, contact plans and noise are matched.

The primary contrast is D−B and the secondary is D−C. Intervals are paired source bootstraps with 2,000 resamples. Native generation at 1,000 and 2,000 updates supplements the original endpoint evaluation to assess learning progress. Teacher-forced checkpoints cover the full milestone schedule.
