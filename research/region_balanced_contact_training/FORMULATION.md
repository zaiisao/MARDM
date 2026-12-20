# Normalized region parameterization

Let R partition states into A={0}, F={1,2}, and N={3,4,5,6}.
For a categorical distribution p over states, define p(s)=rho(r(s))
q(s|r(s)), with rho summing to one over regions and q summing to one
within each region. Apply this independently to the initial distribution
and each transition row conditioned on the preceding state, text, side,
geometry and time. Thus every row is normalized, and the usual seven-state
forward–backward and FFBS remain valid.

A uses the existing seven-way softmax. B initializes each output head to
zero weights and biases log(1/(3 |R(s)|)), giving equal region mass at
initialization for every context and previous state. All parameters then
train freely. C interprets the same seven outputs per row as three region
logits, one free flat conditional logit and three free anterior conditional
logits. The first state in each conditional group has reference logit zero.
Log probabilities are sums of regional and conditional log-softmax values.
C starts with zero output weights and biases, matching B's initial probabilities.
No equal-occupancy penalty is used.

C has six independent probability degrees of freedom per row, just like A.
Every strictly positive categorical row admits the above decomposition.
It changes parameter coordinates and gradient coupling, not the set of
representable categorical distributions. With a fixed finite backbone it may
change the mapping from hidden features to probabilities and hence optimization
and inductive bias. B versus A also changes head initialization, including
zeroing the head weights. B versus C controls initial probabilities.
