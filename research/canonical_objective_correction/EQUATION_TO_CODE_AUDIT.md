# Equation-to-code audit

## Frozen inference

| Quantity | Equation and units | Code and ownership |
|---|---|---|
| Geometry | g[b,f] = SMPL mean, six dimensionless foot-frame coordinates per side | FrozenArmC.smpl_mean and geometry.py. Fixed, no active geometry KL. |
| Contact observations | Sum of log Normal height and pitch densities per frame, plus log Normal horizontal velocity density per transition | likelihood.py:compatibility. Height in m, pitch in radians, velocity in m/s at 20 Hz. Destination support index used at both ends. All 49 pairs retain their classification. Nine fitted scalars are frozen. Gaussian normalizers retained for inference. |
| Contact posterior | q(s|o,g,text) proportional to initial probability times transition probabilities times frame and edge observation densities | chain.py and frozen_armc.py. Forward/backward and FFBS, valid frames/edges only. Log partition measures virtual-observation compatibility. No gradient through discrete paths in generator training. |
| Deployment plan | p(sL|text,g) p(sR|text,g), with time-dependent transitions | prior.py, region_prior.py, inference.py. Length-grouped normalized rows, frozen Stage II. No bilateral coupling. |
| Historical training only | KL(q(g)||p(g)) = 0.5[tr(Sigma_p^-1 Sigma_q) + delta^T Sigma_p^-1 delta - d + log det Sigma_p - log det Sigma_q] | geometry_distributions.py and posterior.py. Historical weak-path NLL and negative log partition also exist. Stage II minimizes expected negative prior log probability under detached node/edge marginals in distill_deployment_prior.py. |

## Generator

* Normalize the 67 RIC channels using pinned HumanML3D mean and standard deviation. z0 = E(x) uses each true frame length and stride four in AE.encode_for_valid_lengths. Frozen AE weights remain fixed. Decode each row at its true token length. Gradients through the decoder reach the predicted latent.
* MAR selects valid targets with the native cosine mask schedule and context corruption. Text and geometry condition MAR. Ordered two-foot, four-frame state features enter the diffusion MLP directly. Direct-only mode bypasses MAR state attention. See MARDM.forward, contact_tokens and direct_contact.
* For each sequence draw one t and noise epsilon. Selected tokens use zt = sqrt(alpha_bar[t]) z0 + sqrt(1-alpha_bar[t]) epsilon. The existing xstart DDIM estimator produces selected clean tokens; unselected tokens retain reference context. Both objectives consume the same assembled predicted z0. canonical_objective.shared_prediction calls the estimator once. The default two-call estimator is the historical t to 0 to -1 path in pidm_ddim.py. Diagnostic masks may explicitly hide all selected tokens. This estimator differs from native iterative sampling.
* Reconstruction is mean over sequences of sum over selected tokens and channels of squared error divided by C times N, where N is the valid token count. Visible tokens have zero reconstruction error. This intentionally weights a fully masked sequence more than a partially masked one at equal error per selected token. Historical native MSE averages selected tokens/features over the batch with independent per-token timestep draws and repeated samples. It remains available unchanged.
* Convert decoded normalized motion to physical RIC units and world joints with recover_from_ric. Support coordinates follow the anatomical foot frame. Each valid foot/frame contributes squared grounded support height divided by contact-height scale squared, squared flat pitch error divided by flat-pitch scale squared, and squared negative minimum support height divided by contact-height scale squared. For valid transitions only STICK adds squared horizontal support velocity divided by stick-speed scale squared. SLIDE/FREE receive no velocity penalty. Sum the two horizontal components before averaging. Fixed scales set units. There are no Gaussian normalizers.
* Each frame term divides by 2F for valid frames F, and velocity by 2(F-1) when positive. Denominators include zero violations and non-applicable states, excluding padding. Average per-sequence values over the batch. The combined objective is Lrec + lambda(Lheight + Lpitch + Lvelocity + Lpenetration). This is a regularizer, not an ELBO or normalized likelihood.
* Legacy MARDM.forward_loss uses native diffusion MSE or the separately selectable continuous NELBO path with timestep-weighted endpoint and reverse KL terms in nelbo.py and DiffMLPs.nelbo_loss. Historical PhysMARD.forward_loss adds a separately sampled full-mask physical NLL with sequence-summed Gaussian terms. Its coefficient and behavior remain available. The corrected mode explicitly selects a different objective.
* Generation uses native MAR commitment and iterative DDPM, text CFG and the frozen contact plan. It does not minimize the regularizer at inference.

## Gradient ownership

The decoder is evaluated with autograd enabled for its input and frozen parameters. Reconstruction reaches MAR and the diffusion head through the DDIM estimate. Physical terms additionally traverse decoded RIC, world joints and support geometry. Contact features are fixed discrete states, with no gradient through FFBS. Geometry and observation scales are fixed inputs. Existing historical geometry-gradient and variance options remain untouched. integration.json checks actual nonzero gradients in the direct projection and output layer.

## Differences from the manuscript

The observation factors remain unchanged for contact inference. Generation regularizers intentionally remove airborne mean height, non-flat mean pitch and SLIDE/FREE zero-centered velocity preferences. Penetration is unilateral. There is no new target sliding speed, airborne clearance or movement floor. Meaningful movement and distinctions between non-sticking states must still be learned from reconstruction and conditioning. Constant scales are a development choice, not a calibrated uncertainty model at all noise levels.

The prior same-prediction investigation measured hypothetical optimizer steps with fixed proxy inputs and saved moments. It did not establish a failed sustained shared-prediction training run. See research/same_prediction_gradient/REPORT.md on the direct-only branch and the preserved historical continuation reports.
