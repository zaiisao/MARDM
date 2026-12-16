# PIDM-style penetration restoration

## Implementation

The generated-motion objective now adds a separate `B_penetration` virtual-observation likelihood to the existing state-conditioned `B_contact`. It is the historical one-sided probit likelihood over HumanML3D ankle/toe joint-center heights (indices 7, 10, 8, 11), with a fixed floor at 0 m and calibration bias `-0.001482228 m` and standard deviation `0.0017036806 m`. Its diffusion-time noise scale remains `sigma / sqrt(alpha_bar_t)`. It sums valid frame/foot contributions per sequence and averages over the batch. No state mask, `c_PIDM`, inverse diffusion-variance weight, or extra coefficient is used.

The same decoded generated-motion estimate and sampled sequence timestep used by the existing contact likelihood feed both terms. Existing contact height, pitch, velocity likelihoods and detached physical tolerance scales are unchanged. The training log records `B_contact`, `B_penetration`, their sum `B`, and separate generator/geometry-posterior gradient norms for the penetration term at initialization and every 10 updates.

The manuscript's optional Eq. (31) expresses nonpenetration as a squared hinge over anatomical support points. The historical production `ground_penetration_nll` instead uses a calibrated probit over four ankle/toe joint-center proxies. This restoration follows the requested historical probabilistic implementation; those proxies are not mesh surfaces.

## Training and evaluation

One 1,000-update J3 run is specified in `experiment.json`. It uses the full-geometry-gradient experiment's seed, data, batch size, AdamW groups and rates, 75-step warmup, EMA, and initialization. Checkpoint binaries and generated arrays remain outside Git. After completion, this report will record the run identity, penetration gradient trajectory, fixed-panel physical and motion-quality comparisons, and any execution limitations.
