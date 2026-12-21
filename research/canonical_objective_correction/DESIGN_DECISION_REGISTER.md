# Design decisions

| Mechanism | Purpose and status | Evidence and rationale |
|---|---|---|
| Direct contact projection | Active, intentional | Ordered within-token states reach the diffusion MLP. Frozen direct-only checkpoint and regression contracts retained. Responsiveness does not establish physical adherence. |
| MAR contact cross-attention | Bypassed, superseded here | Historical dual-pathway and zero-shot removal results preserved. Direct-only training is the relevant comparison. Geometry and text still enter MAR. |
| Conditioning-demanding masks | Off, historical option | Intended to force conditioning use. Historical mask interventions do not establish native physical control. Native cosine selection and corruption remain active. |
| Paired-difference supervision | Off, historical option | Intended to enforce counterfactual response. No evidence justifies adding it to this correction. |
| Penetration likelihood | Historical probit off; unilateral support penalty active | Different observation geometry and interpretation. Ground is fixed at zero in RIC. Validate ground assumptions before interpreting penetration as anatomical truth. |
| Native MSE | Active historical reconstruction-only option | Historical native-only behavior preserved. Corrected reconstruction uses shared DDIM prediction and per-sequence support normalization. |
| Continuous NELBO | Inactive alternative | Endpoint/reverse KL estimator retained for manuscript comparisons. Previous conditioning and scaling confounds motivate native MSE in the development configuration. |
| Physical variance schedules | Constant historical setting; no schedule in new regularizers | PIDM and additive alternatives remain available for historical likelihoods. Neither is validated as a schedule for this regularizer. |
| Geometry gradient | Fixed geometry, detached historical measurement path | No geometry fitting here. Full-gradient historical option remains for other profiles. |
| CAWD | Inactive alternative representation | Native RIC and frozen AE are required for checkpoint compatibility. Historical CAWD results do not establish a solution to suppression. |
| Masking and diffusion | Native cosine mask/corruption; shared sequence timestep for new objective | Native reconstruction-only retains per-token draws. Shared objective uses coherent noise level across a decoded sequence. Inference remains native DDPM with 18 MAR iterations. |
| Independent feet | Intentional prior architecture limitation | Each foot has a normalized chain conditioned on text and geometry. Historical bilateral experiments do not justify changing the frozen prior here. |
| Corrected length handling | Verified and corrected | Real-checkpoint padding differences are in length_audit.json. Grouping preserves unpadded inference. The corrected adapter keys sampled paths by source, crop and seed. Historical adapter mode remains available. |
| Shared prediction | Verified and corrected, opt-in | Integration contract verifies one prediction and one decode. Old separate-prediction implementation remains the default for old profiles. New configuration explicitly selects the corrected path. |
| Generation regularizers | Intentional modeling choice | Only grounded height, flat pitch, sticking velocity and unilateral penetration are penalized. Frozen observation likelihood unchanged. Removing preferences does not teach missing movement semantics. |
| Calibration | Verified numerical scale, scientifically unresolved | Eight train-only length-stratified batches with native training-mode corruption and stratified timesteps. Fixed median gradient ratio. No adaptive balancing or optimizer steps. Movement derivatives are local predictions. |

## Issue classification

* Verified and corrected — separate prediction in joint supervision, encoder padding contamination, contact-prior dependence on batch duration, and batch-dependent corrected path caching.
* Verified but scientifically unresolved — local reconstruction/physical trade-offs, checkpoint compatibility after length correction, and whether shared supervision improves native generation.
* Hypothesis requiring further evidence — fixed tolerances at all noise levels, and residual suppression under sustained optimization.
* Intentional design choice — independent feet, fixed geometry, native RIC, per-sequence valid-support reduction and frozen upstream models.
* Rejected or superseded — treating zero velocity for all transition classes or fixed airborne mean height as generation requirements. Historical code and results remain available.
