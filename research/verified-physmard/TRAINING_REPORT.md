# Corrected PhysMARD training report

**Branch:** `research/verified-physmard`  
**External run root:** `/disk4/jaehoon/physmard_verified_20261217`  
**Status:** P3, P0 (5,000 updates), and J3 (1,000 updates) complete.

## Protocol and provenance

The primary comparison is the previous corrected contact-likelihood recovery run at `/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217`. Its fitted P3 was adaptation-only (0 weak-supervised epochs, 64 label-free updates); the new P3 used the historical 20-epoch weak-supervision schedule plus 64 label-free updates. It is therefore a protocol-matched P0/J3 comparison with a deliberately refit posterior, not a controlled P3-score comparison. All stages used the pinned HumanML3D split and established seeds, optimizers, learning rates, batch sizes, EMA, and update budgets. No checkpoints were added to Git.

- **Base MARDM initializer:** `/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar`, SHA-256 `20b37a9a4d83f5bc252bcf6a2bab37b85baf2490254d3ec100afbf6027949b57`.
- **Frozen AE:** `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar`, SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`.
- **Dataset split:** train/validation IDs manifest SHA-256 `0bc797fda1952dd6da496029fb8bd8a53bf3f972dfa44e55a4f8697ef88f4622`; 512 train and 128 held-out clips.
- **P0:** seed `2026121601`, batch 16, AdamW (`betas=(0.9,0.99)`, weight decay `1e-5`), contact LR `1e-4`, 75-step warmup, EMA `.99`; 3,000 + 1,000 + 1,000 updates. The first two checkpoint metadata files label the arm `L`; the last labels it `P0`. In the actual training loop these arms take the same unshifted P3 conditioning and native reconstruction path; only `S` applies shifted contact plans. The last stage resumes the exact 4,000-update state and names the final arm `P0`.
- **J3:** seed `2026121601`, batch 4, 1,000 updates, AdamW, generator/posterior/tolerance LRs `1e-4 / 1e-5 / 1e-6`, 75-step warmup, EMA `.99`, no clipping, checkpoints at 0, 100, 300, 1,000. Objective remains `A_VLB + B_height + B_pitch + B_velocity - C + D`.
- **Hardware:** NVIDIA RTX A6000s in the existing MARDM environment at `/home/sogang/mnt/db_2/anaconda3/envs/MARDM`. P0 used visible GPU 0; J3 used visible GPU 3 (four A6000 devices were available and CUDA was verified with device access). The saved P3 manifest names an A6000 and `cuda:0`; its physical device index was not preserved separately.
- Full commands/configurations are recorded in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). Full logs and periodic diagnostics are under [`results/training/`](results/training/); checkpoint paths and hashes are in [`checkpoint_manifest.json`](results/training/checkpoint_manifest.json).

## P3 — refit complete

P3 completed 1,280 weak-supervised updates (20 epochs) followed by 64 label-free adaptation updates with the geometry population frozen. Held-out negative contact log partition was `-217.3755`, geometry KL `7.7708` nats, and weak-path NLL `188.7870`. Weak-label MAP agreement was `0.7543`; these heuristic labels are diagnostics, not ground truth. State occupancy 0–6 was `[0.1793, 0.5293, 0.0362, 0.1755, 0.0183, 0.0274, 0.0340]`; mean transition rate was `0.1183/frame`. The fitted checkpoint uses repeat-first-frame velocity statistics, consistent with the historical geometry encoder. Existing trained normalization buffers were not rewritten.

Fitted tolerances (air height mean/SD, contact height SD, flat pitch SD, other pitch mean/SD, sticking/sliding/free speed SD) were respectively `0.11640 m`, `0.06904 m`, `0.02534 m`, `0.10217 rad`, `-0.42623 / 0.29864 rad`, and `0.06040 / 0.22122 / 0.49954 m/s`. Final checkpoint: `/disk4/jaehoon/physmard_verified_20261217/P3/posterior_update_64.pt`, SHA-256 `7fe5eff79b6f9cd5c4a43e78a626e499a7766515ac6d23c28e7da65ec4e0edd6`.

## P0 — 5,000 updates complete

The final full-history loss mean/median were `0.01679 / 0.01585`; unclipped gradient norm mean/max were `0.01210 / 0.16735`. The 5,000-update loss and gradient histories were finite. Final checkpoint: `/disk4/jaehoon/physmard_verified_20261217/P0_final_5000/checkpoint_005000.pt`, SHA-256 `91aed2d50ab36efe76cf190c00df812376716298eaa36d7ef3c8183b968c9b2c`.

The paired contact-plan panel contains 32 motions × two seeds × five plans (natural, shifted, sticking, sliding, airborne), totaling 320 cases. Mean generated fixed-support speeds were `0.573 m/s` natural, `0.539` sticking, `0.579` sliding, `0.646` shifted, and `0.583` airborne. Paired changes from natural were `-0.035 m/s` sticking, `+0.006` sliding, `+0.009` airborne, and `+0.072` shifted. This indicates a modest sticking response and shifted-plan response, with little separation between natural, sliding, and airborne cases. It is not evidence of robust physical control. Per-case values and the intervention manifest are in [`results/evaluation/P0_interventions/`](results/evaluation/P0_interventions/); generated motion arrays remain external.

## J3 — 1,000 updates complete

All 100 sampled training forward/backward records were finite. No clipping occurred. The unclipped total gradient norm had mean `46,064`, median `42,096`, p95 `86,913`, and maximum `138,105`; these large, highly variable norms are a material stability/conditioning concern even though the run completed without nonfinite values. Mean logged terms were `A=-19,578.75`, `B=-1,131.13` (`B_height=-443.27`, `B_pitch=-219.71`, `B_velocity=-468.14`), `C=715.40`, `D=25.40`, and total `-21,399.88`; mean native reconstruction MSE was `0.00561`. Continuous likelihood densities can be negative in nats, so the raw mean total alone is not a physical-quality score.

Term-specific periodic gradient diagnostics (step 100 → 1,000):

- Generator gradient norms: `A` **43,381 → 43,903**; `B` **6,556 → 3,109**. Thus A and B both reach the generator, but A remains larger by about 6.6× at step 100 and 14.1× at step 1,000.
- Geometry-posterior norms: `B` **0.433 → 0.250**, `-C` **1,996.6 → 369.2**, and `D` **289.9 → 310.5**. B now delivers a nonzero geometry gradient, vastly above the historical `2.63e-8`, but remains about 4,600× smaller than `-C` at step 100 and 1,480× smaller at step 1,000. The historical vanishing-gradient mechanism is reduced, not fully balanced.
- At step 100 the `A`-versus-`B` generator cosine was `0.024` overall (`-0.185` vs height, `-0.015` vs pitch, `0.044` vs velocity). At step 1,000 it was `0.012` overall (`0.059`, `-0.006`, `0.036` by physical term). Across periodic samples, total A/B cosine stayed near zero to `0.126`; component cosines vary in sign, so persistent global opposition was not observed.
- Physical-term gradients vary considerably across the diagnostic timestep draws. Among recorded samples, generator gradient norms ranged from roughly `100–3,155` for height, `70–9,464` for pitch, and `527–16,719` for velocity; the largest individual samples included velocity at timestep 20 and pitch at timestep 15. Each timestep had only one to three diagnostic observations, so this is an anomaly screen, not a reliable timestep profile.
- Tolerance parameters changed only slightly over J3 (for example sticking speed SD `0.06040 → 0.06036 m/s`, contact-height SD `0.02534 → 0.02532 m`). Geometry posterior/population means did move; see the 10 periodic snapshots in [`diagnostic_summary.json`](results/training/J3/diagnostic_summary.json).

Raw/EMA checkpoints are outside Git: step 0 `/disk4/jaehoon/physmard_verified_20261217/J3/checkpoint_000000.pt`, step 100 `.../checkpoint_000100.pt`, step 300 `.../checkpoint_000300.pt`, step 1,000 `.../checkpoint_001000.pt` (SHA-256 values are in the checkpoint manifest). The training log is [`training_history.jsonl`](results/training/J3/training_history.jsonl).

## Limits

The refit P3 has no controlled same-schedule predecessor; P0/J3 use the requested established budgets. One 1,000-update J3 run is not evidence of broad training stability. Large gradients, remaining B-to-`-C` geometry imbalance, noisy physical terms, the modest P0 intervention response, and the fixed 256-motion evaluation limit the scientific claim. No post hoc training, loss redesign, or hyperparameter search was performed.
