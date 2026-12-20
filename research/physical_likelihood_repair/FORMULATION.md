# Observation formulation

The original Config C uses fixed left/right SMPL mean geometry. Its frame score
adds a selected-point height Gaussian and a pitch Gaussian. Its edge score uses
a selected horizontal velocity and a zero-mean isotropic two-coordinate
Gaussian with the existing STICK/SLIDE/FREE transition classification. The
original production implementation is unchanged.

The experimental module is opt-in. For state 0 it retains the original pad
height observation. Flat states use heel and pad, forefoot states use pad, and
toe-tip states use tip. Active height log scores are averaged across active
points. The clearance ablation penalizes an inactive point falling below the
mean active height, using a squared hinge scaled by the existing contact height
standard deviation. It imposes no positive clearance margin. The
nonpenetration ablation adds a squared negative-height hinge averaged over all
three points. Rigid geometry may make these inequalities imperfect.

For within-region STICK and SLIDE transitions, the velocity variant averages
the existing zero-mean Gaussian horizontal velocity log scores over active
points. It leaves FREE and region-changing transitions unchanged. Inactive
points are not required to be stationary. The no-pitch variant drops the
explicit pitch term. Physical means, tolerances and transition semantics remain
fixed in the frozen evaluation.

These revised scores are **compatibility potentials**, not normalized joint
densities over correlated support observations. Averaging Gaussian log densities
avoids multiplying identical evidence but does not normalize their product.
Hinges are not Gaussian observation densities. In particular, the all-support
nonpenetration term is identical for every state at a given frame. It cancels
from the normalized state posterior under fixed parameters, although it changes
the partition score and would affect an unsupervised fitting objective.

The region-uniform diagnostic assigns probabilities 1/3 to airborne, 1/3
to flat and 1/3 to anterior, distributing each region's mass uniformly among
its states. It is used only as an independent diagnostic prior. The learned
text-conditioned prior is evaluated separately on captioned HumanML3D validation
motions. UnderPressure has no natural-language captions.
