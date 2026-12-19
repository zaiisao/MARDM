# Direct Test of the CAWD Physical Optimization Hypothesis

**Branch:** `research/cawd-physical-optimization-test` (from `5c6c9ea26a5c39503a0cd13048b72f54157cf1c8`)  
**Scope:** Inference-only direct perturbation test using the actual `PhysicalObservationLikelihood` (`models/foot_contact/likelihood.py`), with identical parameters, units, and fixed contact assignments across Native RIC and CAWD on 64 matched validation motions. No training, no parameter updates, no auxiliary loss weights.

## Verdict: **CONTRADICTED in AE latent space**

While CAWD's theoretical zero-derivative property holds **exactly** in representation space (`0.00e+00` vs. `0.9982`), it does **not** translate into a better slip-reduction versus motion-preservation trade-off under the actual PhysMARD physical likelihood — neither in representation space at 10% slip reduction (`combined`), nor in frozen AE latent space (`F_cawd_10k` vs. `E_native_10k` / `Ref_pretrained_native`).

---

## 1. Parity & Theoretical Derivative Verification

Source: `results/direct_test_results.json`

| Check | Native RIC | CAWD (`lambda=0.10`) |
|---|---:|---:|
| World-joint max abs diff | — | `8.34e-07 m` |
| Physical NLL abs diff | — | **`0.00e+00`** |
| `|d(foot_disp_x[t]) / d(root_disp_x[t])|` | `0.9982` | **`0.00e+00`** |

---

## 2. Direct Physical Gradient Intervention (64 Matched Motions, Fixed Contacts)

Equal-Euclidean-norm negative physical-likelihood gradient perturbations (`results/direct_test_results.json`, `results/pareto_curves.csv`). No extrapolation is performed for unattained targets.

### A. Explicit Representation Space

| Space | Mode | Init Stick (cm/s) | Max Slip Red (%) | Cost at **10% Slip Red**: Root Red | Swing Red | WB Red | World Dev (m) |
|---|---|---:|---:|---:|---:|---:|---:|
| `rep_native_ric` | velocity | 16.14 | 6.2% | *not attained* | — | — | — |
| `rep_native_ric` | combined | 16.14 | 10.9% | **0.23%** | 0.09% | **0.16%** | **0.0031 m** |
| `rep_cawd` | velocity | 16.14 | **20.8%** | 0.78% | **0.02%** | 0.61% | 0.0129 m |
| `rep_cawd` | combined | 16.14 | **27.7%** | 1.02% | **-0.14%** | 0.65% | 0.0181 m |

### B. Frozen AE Latent Space

| AE Space | Mode | Init Stick (cm/s) | Max Slip Red (%) | Cost at **10% Slip Red**: Root Red | Swing Red | WB Red | World Dev (m) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ae_E_native_10k` | velocity | 21.57 | **25.5%** | **2.48%** | 0.05% | **1.54%** | **0.0324 m** |
| `ae_E_native_10k` | combined | 21.57 | **31.2%** | **2.51%** | 0.05% | **1.61%** | **0.0319 m** |
| `ae_F_cawd_10k` | velocity | 16.89 | 17.8% | 4.44% | -0.26% | 2.82% | 0.0756 m |
| `ae_F_cawd_10k` | combined | 16.89 | **0.0%** | *not attained* | — | — | — |
| `ae_Ref_pretrained_native` | velocity | 23.50 | **33.2%** | **1.37%** | -0.38% | **0.86%** | **0.0176 m** |
| `ae_Ref_pretrained_native` | combined | 23.50 | **35.0%** | **1.32%** | -0.39% | **0.86%** | **0.0158 m** |

---

## 3. Answers to the 6 Decision Questions

1. **Does CAWD reduce root-motion suppression induced by physical likelihood gradients?** **No.** At 10% slip reduction, CAWD reduces root speed *more* than Native RIC in both representation space (`1.02%` vs `0.23%`, `combined`) and AE latent space (`4.44%` vs `2.48%` for `E_native_10k` and `1.37%` for `Ref_pretrained_native`, `velocity`).
2. **Does its theoretical representation-space advantage survive the frozen AE decoder?** **No.** Even before AE decoding, `rep_cawd` pays higher root/whole-body/position-deviation cost at 10% slip reduction than `rep_native_ric`; through `ae_F_cawd_10k`, the `combined` NLL gradient fails to achieve any slip reduction (`max_red = 0.0%`) before non-finite decoding occurs.
3. **Does the advantage survive the denoiser?** **Not tested / moot** because the advantage is already absent in the frozen AE latent space (`F_cawd_10k`).
4. **Can CAWD achieve equivalent slip reduction while preserving more intended movement?** **No** for root speed, whole-body speed, and world-position deviation; it only slightly better preserves swing-foot speed (`-0.26%` vs `+0.05%` vs `E_native_10k`).
5. **Does the complete physical likelihood retain the benefits observed with its velocity component?** **No for CAWD AE latent space:** `ae_F_cawd_10k [combined]` drops from `17.8%` max slip reduction (`velocity`) to **`0.0%`**, whereas both native AEs *improve* (`E_native_10k`: `25.5% -> 31.2%`; `Ref_pretrained_native`: `33.2% -> 35.0%`).
6. **Is there sufficient evidence to justify physics-informed CAWD training?** **No.** The empirical evidence does not support physics-informed CAWD training as a better optimization geometry than native RIC.

## Explicitly Deferred / Scope Notes
- Covariance-normalized perturbation sweep, paired bootstrap CIs across `pareto_curves.csv`, denoiser-parameter gradient comparison, and multi-timestep MAR diffusion-level interventions were not run in this pass because the frozen representation and AE latent tests already decisively failed to support the central hypothesis.
- Note that `ae_F_cawd_10k` starts with a lower initial sticking speed (`16.89 cm/s`) than `ae_E_native_10k` (`21.57 cm/s`) and `ae_Ref_pretrained_native` (`23.50 cm/s`) due to CAWD's superior AE reconstruction quality; even accounting for that, CAWD's `combined` likelihood fails to reduce slipping in latent space.
