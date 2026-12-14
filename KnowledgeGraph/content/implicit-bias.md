# Implicit Bias of Gradient Descent

A network is **overparameterized** when it has more free parameters than it needs to fit its training data exactly. Many parameter settings, often computing very different functions, then reach zero training loss. The **implicit bias** of an optimizer is its preference among those equally good solutions: the one it actually finds, without any explicit regularizer asking for it.

## Sources of the bias

- **Initialization:** scale and direction of $w_0$ decide whether training is lazy or rich, and which solution it reaches.
- **Dynamics:** gradient descent learns strong, shared structure before weak, specific structure. In linear networks, modes are learned in order of singular value.
- **Hyperparameters:** step size caps the sharpness of the minima gradient descent can settle in (at most $2/\eta$), and minibatch noise adds its own preferences.

## Simplicity bias

Networks trained with SGD first use the low-order statistics of their inputs, such as means and covariances, and only later use higher-order cumulants (Refinetti, Ingrosso & Goldt 2023). Early in training a linear classifier explains most of what the network does (Nakkiran et al. 2019). Since networks *can* memorize random labels yet fit real structure first, the order comes from the optimizer, not from a limit on capacity.

## Where it shows up

- *Networks Learn Coarse Concepts First*: coarse-to-fine order as an implicit bias, and its exceptions (grokking, shortcut learning).
- *Solution Biases*: the initialization determines the solution.
- *Similar Representations*: when many functions fit, which representation does training pick?
- *Hyperparameters Decide Which Minima Are Reachable*: the step size changes the trajectory and the solution.
