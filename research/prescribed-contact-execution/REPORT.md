# Externally prescribed contact execution audit

## Status

Milestone 1 implementation and fixed-plan validation are complete. All four existing continuation workers have now saved stable update-2,000 checkpoints, with hashes checked against their arm manifests. The existing four-arm update-2,000 diagnostics and controlled-panel generation then occupied all four GPUs, so I did not overlap the full audit with those jobs. A one-motion A/update-1,000 smoke replay has completed on an idle A6000 and produced finite arrays with the expected shapes. The full update-zero control and update-1,000 panel are next; the update-2,000 panel follows after the existing update-2,000 evaluations release their GPUs. No training job was launched, stopped, or changed.

The primary generation remains the requested 1,024 motions: 16 plans × 8 seeds × 4 arms × updates 1,000/2,000. Update zero is a separate no-learned-contact control. The first wrapper version used the number of feet as the frame count; that produced incomplete posterior annotations. The generation arrays are valid, but no posterior results from that version are used. The corrected function uses `ankle.shape[1]`; an explicit `reannotate` mode repairs saved annotations without rerunning generation. Because sharp posterior edge scores caused float32 cancellation (maximum edge marginal sum 1.000505), the existing exact forward/backward function now receives float64 score tensors. The compact normalization recheck will be recorded after all saved panels are reannotated.

The complete update-zero panel is saved (512 motions). In the 256 matched plan comparisons across A–D at each seed, every native and world array was bit-identical across alternatives sharing a caption and length (maximum absolute difference 0). This is consistent with the saved update-zero direct projection being zero and the dual-path adapter output projection also being zero. The result verifies matched RNG replay and the no-learned-contact control; it does not measure learned-plan execution. Per-pair values are in `results/update0_invariance.json`. Update-1,000 generation is currently running across the four A6000s; update-2,000 will follow, then all posterior outputs will be recomputed with the float64 marginal calculation.

## Implementation and plan checks

`run_prescribed_contact.py` expands the user-specified half-open segments without shifting, smoothing, or repairing them. It validates complete non-overlapping frame coverage, state IDs 0–6, lengths divisible by the AE stride of four, and bilateral flight only for the jump plan. The generated `plan_manifest.json` preserves exact prompt text and states. States 4 and 6 do not occur in this panel and will be reported as unsupported.

The generation path calls the existing four-arm runtime loader and `MARDM.generate` directly with the expanded states and fixed `ContactModel.smpl_mean`. It contains no call to `sample_prior()`. For B/D, the same states reach the trained MAR adapter and the direct diffusion physical condition. It retains CFG 1, 18 MAR iterations, the existing 50-step DDPM token sampler, and temperature 1. The seed is reset before each one-motion generation, so corresponding plan alternatives, arms, and checkpoints replay the same random stream. Each saved motion retains denormalized native features, world joints, prescribed states, geometry, P1/P2 node marginals and edge marginals. Posterior inference occurs after generation and never receives the prescribed plan.

The exact posterior checkpoint loaded by the four-arm runtime is the frozen posterior at `/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt`; its SHA-256 is in `checkpoint_manifest.json`. P1 uses its trained text/geometry prior plus the observation likelihood. P2 uses uniform valid initial and transition log potentials plus the same observation likelihood. Both use the repository `exact_edge_marginals` implementation. The API sanity check loaded all 67 state tensors and returned node/edge shapes `[2,T,7]` and `[2,T-1,7,7]`; the corrected wrapper also checks per-edge normalization before replacing saved annotations. These checks verify tensor conventions only, not contact execution.

## Checkpoint provenance

The four-arm branch is based on commit `0494beb2185f06d999066d606204e50544fbdd72`, whose initialization manifest identifies the common mature generator, native AE, canonical normalization, and posterior. Raw update-1,000 checkpoint hashes were re-read and matched their saved arm manifests:

| Arm | Update 1,000 SHA-256 |
|---|---|
| A | `6a923ac85847c8ed85a0b065508563140dbb2b773d37c12329ec3926f64c4bd0` |
| B | `6e371c60d61e7e59da7772e1c5767d660b30dc48404fe5640b68672fb5e60a8d` |
| C | `4134c955ee41840a869d1da4eb6e9038544d4df0856c99d572cf57414efab833` |
| D | `cbcd2d5d105af84248dbbfd7c241cee9165a86b76200818259335773863c2087` |

Update-zero and update-1,000 raw trainable checkpoints are present. The four existing workers completed update 2,000; all four checkpoint hashes are in `checkpoint_manifest.json`. After training, the existing four-arm diagnostics and update-2,000 controlled-panel evaluations were observed running on all four GPUs. I did not compete for those devices. The separate smoke replay used GPU 0 only after its original training worker had exited and before the existing 2,000 evaluation wave started.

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
