# Motion 9581 velocity-supervision reversal trace

## Initial exact replay and attribution

**The first sign reversal occurs in the batch-reduced C2 gradient, before clipping or AdamW.** For source 9581's single-edge AIR block, isolated 64x C2 requests deceleration: its parameter-space target-speed contribution is `D = -g_speed·g_target = -154.12`. Other C2 observations share generator parameters. Same-source blocks from the other diffusion replicas contribute `+245.10`, while other batch sources contribute `+1627.30`. They overwhelm the target block and make complete C2 request acceleration (`D_C2 = +1765.12`). B itself requests deceleration (`D_B = -351.16`). At raw-gradient combination, B+C2 is still locally decelerating at 1x and 4x, then changes sign at 16x (`+90.12`); at 64x it is `+1413.96`. Disposable AdamW and finite-interpolation measurements are being completed for the next milestone.

Here `D < 0` means gradient descent on the component locally slows the identified foot, and `D > 0` means it accelerates it. These are unnormalized parameter-gradient dot products under the native `1/(replicas × batch)` loss reduction, not speed units.

### Exact target identity and replay

The original training batch (replicate 1, 64 sources) was reused. The target is batch item 43/source 9581, diffusion replica 1, right foot, AIR state 0, edge 34→35. The state-selected support point is PAD (index 1); both endpoint frames map to latent token 8, which is masked. The initial speed reproduces at 76.3246 cm/s versus 58.3040 cm/s recorded. The original replay reproduces B at 75.7136 cm/s and C2 at 1x/4x/16x/64x at 75.7800/75.9937/76.6553/76.9797 cm/s. The batch hash is `de21178b408327916dedc33b24f857c708295a73fd70cd0369c2d55088f6f786`; checkpoint SHA-256 is `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`.

Predicted/reference support velocities are `(0.7582626, -0.0870742)` and `(0.5817205, 0.0391994)` m/s in XZ; magnitudes are 0.7632458 and 0.5830397 m/s. At t=12, `tau_base=0.2487265 m/s`; at 64x, `tau_eff=0.03109081 m/s`, variance `0.0009666383`, native denominator 256. The one-edge variation feature is zero for both prediction and reference and contributes no derivative; the coherent feature reduces to the direct speed magnitude.

### Local derivative and representation trace

| Stage | Requested speed change under descent on target block | Direction reversed? |
|---|---:|:---:|
| Horizontal support velocity (XZ) | −0.728225 directional derivative | No |
| World support positions | −582.580 | No |
| Decoded motion representation | −4.86782 | No |
| Predicted-clean AE latents | −1.86333 | No |
| DiffMLP masked output before prediction assembly | −1.86333 | No |
| All trainable generator parameters, isolated target block | −154.1245 | No |

The analytical velocity gradient is `(0.7234703, −0.0830789)`; autograd agrees to below `1e-7` absolute component error. The first central finite-difference check used float32 and epsilon `1e-5`, so a float64 finite-difference check will replace that rough check in the completed report. The required sign identity holds through every measured differentiable representation.

### C2 partition and original-objective contributions at 64x

| Loss component | D contribution to target speed | Direction |
|---|---:|---|
| Isolated target AIR block | −154.1245 | Decelerates |
| Other blocks, same foot and replica | +33.7014 | Accelerates |
| Opposite foot, same replica | +13.1696 | Accelerates |
| Same source, other diffusion replicas | +245.0999 | Accelerates |
| Other source examples in the batch | +1627.2956 | Accelerates |
| Complete C2 | +1765.1211 | Accelerates |
| Reconstruction | −281.8066 | Decelerates |
| Existing STICK velocity | −68.4552 | Decelerates |
| Grounded height | −1.0982 | Decelerates |
| Flat pitch | +0.1969 | Accelerates |
| Penetration | −0.0058 | Decelerates |
| AIR height | −0.0258 | Decelerates |
| Complete B | −351.1576 | Decelerates |

The mutually exclusive source/replica/foot partition sums to complete C2 within numerical reduction tolerance. Other underpredicted AIR blocks are the largest opposing category (`+4092.0` at 64x); overpredicted AIR blocks contribute `−1234.9`, underpredicted SLIDE `+12.0`, overpredicted SLIDE `−535.2`, and near-stationary blocks `−414.8`.

By non-overlapping trainable parameter group, complete C2 contributes `+185.12` through MAR transformer parameters, `+36.07` through the contact-conditioning projection, `+1235.87` through remaining DiffMLP parameters, and `+308.06` through other trainable parameters. The isolated target block contributes negative values in every group. No decoder or shared layer reverses the isolated block derivative; cross-example gradient aggregation does.

### Provenance and scope

The raw update-2,000 checkpoint, original matched batch, sampled contact paths, fixed t=12, RNG/noise, inference batch multiplication, normalization, frozen AE, and geometry were reused. The exact replay ran on an NVIDIA RTX A6000 with the original TF32 settings. No training or persistent parameter update was performed. Compact evidence is in `results/reversal_trace/initial/`; full replay artifacts are on the server under `/disk2/janine/mardm_frozen_velocity_counterbalance/reversal_trace/`.
