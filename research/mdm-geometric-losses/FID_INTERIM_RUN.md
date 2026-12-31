# Interim distributed FID run status

This note records the verified setup for the single-repetition sample-sharded FID run. It is not a completed metric report; no shard result archives or pooled metrics had been written at the status check.

## Frozen evaluation input

- Snapshot: `/disk2/janine/mardm_geometric_losses_clean_endpoint_20270101/fid_distributed_single/checkpoint_snapshot.tar`
- Snapshot SHA-256: `3fc7cd913dbaeaa61212220ef5fd2d2f9675ec38d0efd04edd5b6e10a41a6cd2`
- Snapshot training update: 24,895
- Checkpoint was copied from the latest stable saved EMA checkpoint. Evaluation reads this snapshot, so training can continue independently.

## Run configuration

- Dataset: HumanML3D test split, 4,384 examples
- Devices: GPUs 1, 2, and 3; GPU 0 remains allocated to training
- MAR iterations: 18
- CFG: 4.5
- Temperature: 1.0
- Seed: 3407
- Multimodality: disabled
- Inference batch: four 32-example retrieval groups per worker batch (128 where full)
- Retrieval/matching metrics retain intact 32-example candidate groups.
- Each test index is assigned once; the evaluator checks that pooled shard IDs are unique and cover the complete test split before calculating one global FID.
- Ground-truth and generated embeddings are pooled across all shards before FID calculation.

## Current status

At the status check, all three inference workers were active on GPUs 1–3. No completed shard archive or aggregate metric file was present yet. Run log: `/disk2/janine/mardm_geometric_losses_clean_endpoint_20270101/fid_distributed_single/run.log`.

The evaluator implementation is in `evaluate_fid_distributed.py`. Its completed results, per-motion CSV, profile, checkpoint digest, generated motion tensors, and pooled embeddings will be published separately after the shard and coverage checks finish. Large generated tensors and embeddings remain on the research server.
