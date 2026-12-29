# Externally prescribed contact execution audit

## Status

Milestone 1 implementation and fixed-plan validation are complete. The posterior readout API was checked against the actual frozen posterior checkpoint. GPU generation has not started: all four A6000s are currently occupied by the existing four-arm continuation workers. Those workers are still active; the latest shared log tails are at update 1,800 and no update-2,000 checkpoints have been written. I have not launched, stopped, or changed those workers. The update-zero control and update-1,000 panel will run as soon as the existing jobs release the GPUs, followed by update 2,000 after the same runs save consistent checkpoints.

The primary generation remains the requested 1,024 motions: 16 plans × 8 seeds × 4 arms × updates 1,000/2,000. Update zero is a separate no-learned-contact control.

## Implementation and plan checks

`run_prescribed_contact.py` expands the user-specified half-open segments without shifting, smoothing, or repairing them. It validates complete non-overlapping frame coverage, state IDs 0–6, lengths divisible by the AE stride of four, and bilateral flight only for the jump plan. The generated `plan_manifest.json` preserves exact prompt text and states. States 4 and 6 do not occur in this panel and will be reported as unsupported.

The generation path calls the existing four-arm runtime loader and `MARDM.generate` directly with the expanded states and fixed `ContactModel.smpl_mean`. It contains no call to `sample_prior()`. For B/D, the same states reach the trained MAR adapter and the direct diffusion physical condition. It retains CFG 1, 18 MAR iterations, the existing 50-step DDPM token sampler, and temperature 1. The seed is reset before each one-motion generation, so corresponding plan alternatives, arms, and checkpoints replay the same random stream. Each saved motion retains denormalized native features, world joints, prescribed states, geometry, P1/P2 node marginals and edge marginals. Posterior inference occurs after generation and never receives the prescribed plan.

The exact posterior checkpoint loaded by the four-arm runtime is the frozen posterior at `/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt`; its SHA-256 is in `checkpoint_manifest.json`. P1 uses its trained text/geometry prior plus the observation likelihood. P2 uses uniform valid initial and transition log potentials plus the same observation likelihood. Both use the repository `exact_edge_marginals` implementation. A CPU API sanity check on two synthetic 8-frame ankle/toe traces loaded all 67 posterior state tensors and returned shapes `[2,8,7]` for node marginals and `[2,7,7,7]` for transition marginals; node and edge marginal normalization errors were at most `1.2e-7` and `1.1e-5`. This verifies tensor conventions only, not contact execution.

## Checkpoint provenance

The four-arm branch is based on commit `0494beb2185f06d999066d606204e50544fbdd72`, whose initialization manifest identifies the common mature generator, native AE, canonical normalization, and posterior. Raw update-1,000 checkpoint hashes were re-read and matched their saved arm manifests:

| Arm | Update 1,000 SHA-256 |
|---|---|
| A | `6a923ac85847c8ed85a0b065508563140dbb2b773d37c12329ec3926f64c4bd0` |
| B | `6e371c60d61e7e59da7772e1c5767d660b30dc48404fe5640b68672fb5e60a8d` |
| C | `4134c955ee41840a869d1da4eb6e9038544d4df0856c99d572cf57414efab833` |
| D | `cbcd2d5d105af84248dbbfd7c241cee9165a86b76200818259335773863c2087` |

Update-zero raw trainable checkpoints are present and their hashes are recorded in the manifest. Update-2,000 is currently absent. The four existing training workers (A–D, each resuming from its update-1,000 checkpoint) were observed active at updates 1,700–1,800; their four GPUs were at roughly 6–6.7 GiB resident each. No inference was launched while they were active.

## Reproduction

From this checkout, run static plan expansion and validation with:

```bash
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  research/prescribed-contact-execution/run_prescribed_contact.py validate
```

After the existing training workers finish, run one arm/checkpoint on one GPU with:

```bash
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  research/prescribed-contact-execution/run_prescribed_contact.py generate \
  --arm A --step 1000 --device cuda:0
```

Omitting `--plan` and `--seed` runs all 16 plans and all eight seeds. Use distinct idle A6000s for separate arms only after the four-arm training run has completed. The script refuses CPU generation.

## Interpretation boundary

No motion-level execution results are available yet. A sequence match, posterior score, or planned-state agreement will not be treated as independent ground truth; physical support-point speed, height, clearance, penetration, and root/relative-foot movement will be reported separately. The prescribed plans are deliberate kinematic schedules, not proof of full-body dynamic feasibility. No result from this incomplete milestone supports a claim about which architecture executes contact best.
