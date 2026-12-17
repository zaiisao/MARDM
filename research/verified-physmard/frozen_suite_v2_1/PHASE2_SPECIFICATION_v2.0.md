# PhysMARD verification specification v2.1

Status: corrected v2.1 specification snapshot. The original v1 and v2.0 specifications, suites, hashes, reports, fixes and mutation results are frozen and remain unchanged. V2.1 corrects only mathematically invalid fixtures/assertions documented in `CORRECTIONS_FROM_v2.0.md`; it does not redefine v1.

## 1. Reference reconciliation and precedence

Reference identities used for this supplement:

- Project manuscript, `Contact-Aware Fine-Tuning of MARDM with a Pretrained Latent-CRF Teacher and Physics-Informed Virtual Observations`, October 2026, 27-page PDF, SHA-256 `1052bf191ec4c6bf15a9674de9cf5e5293079907767041cb5020197b3352fc40`. Relevant sections: 4.2–4.3, 5.4–5.7, 8–10, 11.5–11.7, 12–15.
- Original MARDM repository baseline `4579ec83a97340f5bffcad71ccbc212c0735028d`, paper arXiv:2411.16575 / CVPR 2025. Its continuous-token MAR/diffusion path, native mask rate, noise prediction and outer generation schedule are inherited where this supplement does not specify otherwise.
- PIDM source snapshot referenced by the imported DDIM utility: `jhbastek/PhysicsInformedDiffusionModels` commit `733aeb0fe8e56f8d1b3aaf9ff24f340438c20d9a`; paper arXiv:2403.14404. PIDM's virtual-observation likelihood motivates B, but does not define the current total objective.
- Current target protocol remains v1 `SPECIFICATION.md` section 0 and its NELBO-inspired A+B−C+D definitions. That approved protocol takes precedence over earlier manuscript examples where they conflict.

### Explicit protocol deviations

1. **Motion representation.** The manuscript's illustrative FK sequence is 69-dimensional and Z-up; the current target protocol uses normalized 67-channel HumanML3D RIC motion, 22 joints, Y-up, 20 Hz, recovered through the MARDM HumanML3D conversion. Geometry and physical residuals use recovered world coordinates in metres with floor Y=0. Do not feed 69D manuscript tensors to this target.
2. **Objective.** The current objective is the v1 NELBO-inspired `A + B - C + D`: continuous Gaussian VLB A, raw generated-motion contact NLL B, recorded-motion log evidence C, and geometry KL D. It omits `c_PIDM`, inverse diffusion-variance weighting and a diffusion-step multiplier on B. This is not the manuscript's Eq. (43), not an exact ELBO and not permission to add a coefficient or penetration term.
3. **Representation bridge.** The current decoder maps latent tokens to normalized `[B,F,67]` HumanML3D motion. Unnormalize exactly once before world-joint recovery. Any checkpoint with a different channel convention/latent scaling is incompatible even if tensor widths match.
4. **Contact classes.** Seven state IDs and the shared transition classifier are exactly as v1. Sticking is a self-transition of 1, 3, or 5; sliding is another transition within one of regions `{1,2}`, `{3,4}`, `{5,6}`; free is every other pair, including airborne transitions. For a velocity edge use the destination state's support point. This is the corrected current protocol, not an inferred truth label.

## 2. Shapes, padding and alignment (N)

Canonical external layouts for test APIs:

| Value | Shape / dtype | Meaning |
|---|---|---|
| normalized motion | `[B,F,67]`, floating | HumanML3D RIC; lengths in physical frames |
| recovered joints | `[B,F,22,3]`, floating | world X/Y/Z, Y-up |
| ankle/toe | `[B,2,F,3]`, floating | left then right |
| geometry `g` | `[B,2,6]`, floating | left then right; six local foot-length coordinates |
| contact path `s` | `[B,2,F]`, int64 | state IDs 0–6 |
| latent | external `[B,C,L]`; canonical test view `[B,L,C]` | temporal stride 4 |
| valid token mask | `[B,L]`, bool | `True` means a real token |
| key-padding mask | `[B,K]`, bool | `True` means exclude this key |

For frame-to-token contact alignment, token `ell` summarizes exactly frames `4*ell ... 4*ell+3` (zero-based), and the two foot keys are interleaved per token: `[ell0-left, ell0-right, ell1-left, ell1-right, ...]`. Thus contact token `2*ell+u` maps to foot `u` and latent token `ell`. Padded frames never enter a valid four-frame group; padded contact keys are masked. A partial final group is outside the standard stride-4 training contract and must be rejected or handled through an explicitly declared alternate layout, not silently averaged with padding.

Geometry tokens preserve left/right order and are time-independent, with one token per foot. Contact tokens preserve temporal and foot identity. For valid keys, changing one foot's geometry or one frame-group's states must not relabel another side or group. Tests may inject semantic embedding/projection weights; their independent oracle must not import target projections.

Attention contracts from manuscript Eqs. (33)–(38): motion queries are `[B,L,H]`; geometry keys/values `[B,2,H]`; contact keys/values `[B,2L,H]`; geometry cross-attention runs before contact cross-attention after the existing MARDM block. Key softmax is over keys independently per query/head. Geometry and contact have distinct Q/K/V/output projections. For published baseline dimensions `H=256`, eight heads (head width 32). Query padding outputs are ignored; padded keys cannot affect valid queries. At initialization, each added cross-attention output projection and bias are zero, so each residual branch is exactly identity regardless of condition values.

The published manuscript specifies mean pooled four-frame state embeddings. An implementation may additionally expose an explicitly zero-initialized order-sensitive four-frame residual. V2 tests must distinguish the pooled alignment contract from this optional residual and must not demand a particular learned residual value. If the residual path is exposed, its initialization is zero and its state embedding order is chronological.

## 3. Masking, CFG and edit semantics (N/P)

- For a nonempty sequence, training mask count is `round(valid_length * cosine_probability)`, clamped to `[1, valid_length]`; priorities are sampled only over valid tokens. Padding is never selected. Selected target tokens, random replacement tokens and mask-token replacements are distinct masks.
- Native MARDM replacement probabilities remain 0.10 random-noise replacement and 0.88 mask-token replacement among selected tokens not already replaced; the rest remain visible. Exact tests inject the random draws or verify the declared Bernoulli distribution, not a target-generated sample.
- For editing, `edit_mask=True` means permitted/editable. The actual region is `edit_mask & valid_token_mask`. A nonempty region keeps the original minimum-one count, capped by its size. An empty region selects no tokens; a batch may mix empty and nonempty regions. If no row selects tokens in an iteration, do not call the diffusion sampler. Noneditable valid latents are copied exactly; padding is zero on return.
- The outer generation schedule uses original MARDM cosine unmasking over valid lengths and keeps already-filled tokens fixed. Inner sampling uses the model's declared native sampler and temperature.
- CFG is on text only. With `cfg=1`, run one conditional prediction. With `cfg!=1`, use the standard `uncond + cfg*(cond-uncond)` result. Geometry and contact keys are identical in conditional and null-text branches. `force_mask=True` means use only the null-text prediction, skip CFG extrapolation, and still sample latents. A selected-token mask is duplicated only for a genuinely doubled prediction batch; sampled tokens scatter back to selected original positions only.
- Hard pseudo-reordering is off by default (original MARDM default). If enabled, the mask-derived query permutation and its inverse must preserve token identity. When an attention mode has position-aligned/local contact keys, apply the same permutation to the contact keys and their padding mask before attention, then restore outputs. Global attention keeps all valid keys available. Test mathematical correspondence under both modes without asserting the option was historically used.

## 4. Posterior and deployment prior (N)

- Geometry encoder input per foot is the 15D feature tuple in v1. It shares encoder weights across sides, uses explicit side IDs and valid-length pooling. The geometry posterior uses a full lower-triangular Cholesky factor with positive diagonal; its mean is anatomically transformed as `mu_anat + chol_anat @ delta`. The text geometry population mean is directly additive `mu_anat + delta`. This distinction is required.
- Full covariance KL is `KL(q || p)`, summed over six geometry coordinates. Joint objective D applies `relu(KL - 0.1)` **per foot distribution**, then sums the two feet and averages over sequences. It must not floor the already-summed bilateral KL.
- For fixed geometry, chain logZ is the sequence-level sum of normalized frame and edge log-potentials over valid frames. `gamma` and `xi` are exact forward-backward marginals; their gradients with respect to node/edge scores equal the respective marginals. Padded evidence contributes zero. FFBS samples one coherent path per foot conditional on geometry; state samples are detached.
- The train-time posterior fit term retains the configured weak-path weight and exact original per-foot/sequence reduction. Weak labels are heuristic supervision, not ground truth. The test ABI must inject geometry noise and paths/RNG; do not replace the production posterior fit calculation with test math.
- Deployment draws geometry from the text-conditioned geometry population for each side, then a path from the text/geometry-conditioned normalized Markov prior. It has no recorded-motion inputs. Initial logits normalize over seven states; each transition row normalizes over destination state. Text CFG does not drop geometry or contact.

## 5. Objective pathways and gradients (N)

| Term | Definition and reduction | Expected trainable gradient destinations |
|---|---|---|
| A | continuous Gaussian decoder NLL at diffusion `t=0`; reverse Gaussian KL at `t>0`; sum latent dimensions; multiply each uniformly sampled token contribution by `T`; sum selected tokens per sequence; average replicas, then sequences | selected generator parameters; geometry posterior only indirectly through reparameterized geometry conditioning |
| B | generated-motion Gaussian height, pitch, and support-velocity NLL; include normalization constants; sum valid frames/edges and both feet per sequence; average sequences; no `T` multiplier | selected generator parameters through differentiable estimate/decoder; geometry posterior only through conditioning. Geometry is detached at the direct physical-measurement boundary; physical scales/tolerances are detached snapshots. |
| `-C` | negative of exact recorded-motion contact marginal log evidence; sum valid sequence observations and both feet; average sequences; do not frame-normalize or include generator output | geometry posterior, contact prior, and physical tolerance parameters through the recorded likelihood; no generator or geometry-population gradient |
| D | full-covariance posterior-to-population geometry KL with 0.1 free-nats floor per foot, bilateral sum, sequence mean | geometry posterior and geometry population only |

The optimizer objective is `A + B - C + D`. B uses the specified two-call deterministic DDIM clean-motion proxy, retaining graph through both calls and through a frozen decoder's input; decoder parameters receive no gradient. A and B use independent injected masks/timesteps/noise. Discrete FFBS paths and B calibration are treated as fixed within a generator step. C is computed from recorded foot features, never generated motion. No score-function gradient is used for paths.

For tests of individual gradient ownership, use isolated leaves or parameter groups and report `None` separately from finite zero. A/B can produce zero upstream posterior gradients at zero-initialized residual outputs; this is not a failure if the allowed path is structurally present. Check nonzero condition-output-projection gradients at initialization and upstream projection gradients after making the zero output projection nonzero. Do not demand all added Q/K/V gradients on the exact first backward pass.

## 6. Freezing, checkpoints and data (N/P)

- Frozen elements for the joint objective: deterministic motion encoder, decoder weights, text encoder and fitted teacher components as designated by arm/config. Frozen decoder still propagates input gradients. Teacher parameters not enabled in the current arm cannot update.
- J0/J1 train only the configured generator parameter set; J2/J3 additionally enable the posterior groups specified by `joint_parameter_groups`. Groups are disjoint and complete for that arm. Do not perform real optimizer updates; verify with disposable scalar/tiny parameters or pure policy arithmetic.
- EMA updates only declared trainable tensors; frozen tensors remain bitwise equal. A synthetic known-value update must match `ema_new = decay*ema_old + (1-decay)*raw_new` for each included tensor.
- A generator checkpoint must identify exact base/AE identity, representation (`HumanML3D-RIC-67`, stride 4), latent width/scaling, diffusion sampler and beta schedule, side order, state order, geometry statistics, and raw/EMA variant. New parameters must have explicit initialization. Mismatched metadata/key/shape/dtype fails closed; inherited base keys cannot silently remain random. P0 delta loading may intentionally omit unchanged base tensors but must record that base identity and trainable delta keys.
- Dataset tests use in-memory synthetic clip rows and embeddings only. Clip/text identity remains paired through collation; left/right order and valid lengths are retained; padding is excluded from feature statistics. Feature statistics are train-split only and applied unchanged. Normalization is applied once.

## 7. Evaluation contracts and physical diagnostics

Evaluation correctness is N for defined quantities; real-world desirability is Q and never authorizes changing A/B/C/D.

- Root/world speed is Euclidean horizontal displacement of joint 0 times 20 Hz over valid adjacent frames; do not score a nonexistent interval before frame 0 or after each valid sequence end.
- Historical joint-center penetration uses HumanML3D joints `[7,10,8,11]`, floor Y=0, valid foot-joint samples only; rate at threshold `d` is `count(y < -d)/n_valid`; depth is `max(-y,0)`. Thresholds include 1, 5, 10, 20 mm. This is a joint-center proxy, not mesh collision.
- B6 plantar support metrics use the named inferred B6 state to select PAD/TOE_TIP and must be reported separately from geometric joint-center measures. Inferred B6 labels are not ground truth. Coverage is the fraction of valid foot frames with state != airborne.
- Pair results by stable clip/seed ID; duplicate, missing, or mismatched IDs fail. Caption strata are deterministic under the frozen categorizer supplied with any v2 evaluator fixture. Per-sequence metric averaging and pooled valid-sample averaging are distinct fields and must not be conflated.
- Drift/jitter filtering and root-foot cancellation have no single source-independent algorithm in the cited paper. V2 may test historical evaluator outputs against independently reimplemented, explicitly supplied filters, but may not invent a strict desirability threshold. If no exact filter definition is frozen with the v2 ABI, report these as Q/coverage gaps.

## 8. Remaining mathematical ambiguities

1. A one-frame geometry-encoder input has no observed finite-difference interval. The chain and likelihood support length one; the geometry encoder contract is restricted to `F>=2` unless a later supplement defines a boundary velocity. It must fail explicitly rather than fabricate a direction/speed. This leaves the v1 standalone chain length-one behavior intact.
2. The project manuscript defines the first observed velocity as zero, while frozen v1 geometry-feature ABI defines the first encoder velocity by repeating the first available interval. V1 is immutable. V2 must preserve that frozen feature ABI and test train-stat/encoder feature consistency as its own question; do not silently swap the convention. Record any resulting finding.
3. Nonfinite valid observations, zero ankle-to-toe length, vertical foot direction, and undefined flat-angle denominator have no finite physical frame. They are invalid inputs and must be rejected at a public validated boundary. Padded entries may be arbitrary finite values and cannot change valid outputs/gradients. Nonfinite padding itself is not part of the accepted ABI unless separately versioned.
4. AE convolution boundary behavior for variable-length padded batches is not specified by a mathematical paper; test padding invariance with a documented pointwise/mock decoder and report actual frozen-AE receptive-field dependence as a limitation if it exists.
5. Exact schemas for production historical checkpoint formats and evaluator outputs are per-file contracts. V2 must name and fixture the supported on-disk/in-memory schemas; unknown variants fail closed. Do not guess undocumented metadata keys.

## 9. Test policy

Mandatory tests are CPU float64 synthetic tests where practical, with targeted float32 smoke cases. Test author supplies independent scalar and vector oracles, hand-computed small attention/Markov examples, exact randomness, gradient checks, and a predeclared mutation list. No checkpoints, training, optimizer update, data download or GPU experiment. Q diagnostics are structured evidence and not pass/fail. Freeze tests and their file hash manifest before any import/execution against production.
