# Upstream-aligned continuation

## Outcome

Stopped at 25 updates. The raw model reduced fixed-plan sticking speed substantially, but moving-source root and swing speeds fell 66.7% and 63.6%. Both exceeded the pre-existing 30% severe-stop threshold at the first evaluation. The continuation failed movement preservation. There is no evidence here of a motion-preserving physical correction. Updates 50–1,000 were not run.

## Verification and calibration

The native DDPM-xstart loss and parameter gradients matched exactly with contact and physics bypassed under the same RNG state. A real pretrained forward/backward pass verified one denoiser call, identity of the captured selected predictions, finite nonzero physical gradients, frozen AE/contact/CLIP ownership and the seven constant-state velocity gates. Only the three sticking self-transitions contribute velocity loss.

The eight length-stratified training batches used native fourfold token sampling and native reconstruction reduction. The median reconstruction/physical gradient-norm ratio was **0.00027865920585202944**. The historical coefficient was not reused. Median unweighted loss and gradient norm across these batches are below. Full batch-level results and parameter ownership are in [preflight.json](preflight.json).

| Term | Loss | Gradient norm |
|---|---:|---:|
| Reconstruction | 0.006171 | 0.02877 |
| Height | 0.4503 | 6.085 |
| Pitch | 0.9159 | 11.518 |
| Sticking velocity | 9.3421 | 84.806 |
| Penetration | 0.7475 | 10.330 |
| Total physical | 11.3429 | 87.700 |

The run started from the pinned physics-ready direct profile, with frozen upstream components, native 196-frame padded AE encoding and valid-length decoding. The existing regularizers consumed the native selected predictions, decoding replicas separately. AdamW used fresh state, LR 2e-5, betas (0.9, 0.99), zero decay, clipping at 1 and EMA 0.999. The fixed 48-source panel used matched seeds, CFG 1, 18 MAR iterations and 50 DDPM steps. See [config](config.json) and [training log](results/train_log.jsonl).

## Native generation

Raw update 25 versus raw initialization. Changes and 95% paired source-bootstrap intervals are in [the paired results](results/00025_paired.json). Different denominators reflect availability of the relevant measurement.

| All-source metric | Initial | Update 25 | Paired change [95% CI] | n |
|---|---:|---:|---:|---:|
| Sticking speed, cm/s | 38.09 | 8.82 | -29.27 [-35.17, -23.93] | 46 |
| Episode drift, cm | 17.85 | 4.45 | -13.40 [-17.17, -10.24] | 46 |
| Contact event F1 | 0.213 | 0.034 | -0.179 [-0.244, -0.113] | 39 |
| Event error, s | 0.390 | 0.472 | +0.082 [0.049, 0.114] | 39 |
| Root speed, m/s | 0.367 | 0.117 | -0.250 [-0.322, -0.190] | 48 |
| Swing speed, m/s | 1.053 | 0.372 | -0.680 [-0.811, -0.551] | 38 |
| Body speed, m/s | 0.672 | 0.205 | -0.467 [-0.548, -0.395] | 48 |
| Penetration, cm | 0.405 | 0.344 | -0.061 [-0.116, -0.007] | 48 |
| Text cosine | 0.445 | 0.424 | -0.020 [-0.096, 0.053] | 48 |

On moving captions, root speed fell from 0.432 to 0.144 m/s (n=32, change -0.288, CI [-0.384, -0.210]), swing from 1.112 to 0.405 m/s (n=31, change -0.707, CI [-0.847, -0.573]). Sticking speed fell from 41.04 to 9.28 cm/s (n=30). Event F1 fell from 0.244 to 0.040 (n=31). Root travel fell from 2.172 to 0.676 m. Reduced sliding coincides with severe movement suppression and poorer contact execution.

EMA moving root and swing ratios were 0.980 and 0.984, with sticking ratio 0.981. EMA therefore preserved movement at this point but did not achieve the physical improvement target. It does not override the raw stop.

The mean training reconstruction loss over 25 updates was 0.00548, with height 0.437, pitch 0.822, velocity 6.221 and penetration 0.679. Low reconstruction loss did not guarantee healthy native generation.

Contact compliance uses geometry-derived grounding against supplied plans. Mean response to shifted and side-swapped plans fell from 0.158 and 0.110 to 0.048 and 0.016 in raw generation. The slide-swap response fell from 30.86 to 7.18 cm/s. These are plan-response diagnostics, not independent contact ground truth. Full per-source plan variants are in the compressed result files.

## Artifacts and limitations

[Checkpoint manifest](checkpoints.jsonl) records the SHA-256 of the raw/EMA pair at update 25 on server storage. [Animation index](animations.json) contains paths and hashes for matched saved examples. The initial evaluation first failed at output creation before any optimizer update. The directory handling was fixed and the unchanged initialization was evaluated again. Failed baseline artifacts remain on server storage.

This is one training trajectory and an exposed evaluation panel. The observed speed changes establish suppression alongside lower sliding, without uniquely attributing every sliding change to suppression. No additional training, architecture changes, coefficient sweeps or automatic repairs were performed.
