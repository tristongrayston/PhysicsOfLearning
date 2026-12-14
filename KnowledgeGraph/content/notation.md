# Notation

Physics and machine learning grew up with separate notation, and this course borrows from both, so some letters mean different things in different places. This page lists the conventions and every symbol that changes meaning between pages. When a page uses a symbol in an unusual way, it says so.

## Conventions used throughout

| Symbol | Meaning |
|---|---|
| $w$ | all of a model's parameters (weights), as one vector |
| $W, W_1, W_2$ | weight matrices of individual layers |
| $L(w)$ | the training loss |
| $\nabla L$ | gradient of the loss with respect to $w$ |
| $\eta$ | learning rate (step size) |
| $t$ | training time; for gradient flow, $t = k\eta$ after $k$ steps |
| $B$ | batch size |
| $N$ | number of training examples, *or* (in scaling laws) number of parameters, *or* (in physics) number of spins; see below |
| $\lambda_{\max}$ | sharpness, the largest Hessian eigenvalue |
| $x, y$ | an input and its target |
| $f(x)$, $f_w(x)$ | the function the network computes |
| $\mathbb{E}$, $\langle \cdot \rangle$ | expectation (physicists write $\langle \cdot \rangle$) |
| $\lVert \cdot \rVert$, $\lVert \cdot \rVert_F$ | vector length, Frobenius norm of a matrix |

## Symbols that change meaning

| Symbol | Meaning | Where |
|---|---|---|
| $H$ | Hamiltonian (energy of a microstate) | *Statistical Mechanics Basics*, *Ising Model & Ferromagnets*, *Mean-Field Theory* |
| | Hessian of the loss | *Hessian & Curvature*, *Descent Lemma & β-Smoothness*, *Minibatch Gradient Noise* |
| | matrix of hidden activations (neurons × inputs) | *Tools for Representational Alignment*, *Similar Representations Across Networks* |
| $\beta$ | inverse temperature $1/k_BT$ | physics pages |
| | smoothness constant (gradient is $\beta$-Lipschitz) | *Multivariable Calculus*, *Descent Lemma & β-Smoothness* |
| | teacher weight vector | *Areas of the Weight Space have Particular Solution Biases* (silent-alignment experiment) |
| $L$ | loss | everywhere |
| | depth of the Random Hierarchy Model | *Hierarchical & Compositional Data Models* |
| | "$L$-smooth" = $\beta$-smooth | optimization literature |
| $\alpha$ | output scale factor (rich vs lazy) | *Rich vs Lazy Training*, *Areas of the Weight Space have Particular Solution Biases* |
| | Zipf / power-law exponent | *Power Laws*, *Loss Is Set by Scale* |
| | scaling exponents $\alpha_N, \alpha_D, \alpha_C$ | *Loss Is Set by Scale* |
| | index of a singular mode ($s_\alpha$, $u_\alpha$, $v_\alpha$) | *Deep Linear Network Dynamics*, *Eigendecomposition & SVD* |
| $s$ | a microstate; a single spin $s_i$ | physics pages |
| | singular value $s_\alpha$ (strength of a mode) | *Deep Linear Network Dynamics*, *Networks Learn Coarse Concepts First* |
| | branching factor of the Random Hierarchy Model | *Hierarchical & Compositional Data Models* |
| $u_\alpha$ | left singular vector (output pattern of mode $\alpha$) | *Eigendecomposition & SVD* |
| | learned strength of mode $\alpha$, $u_\alpha(t)$ | *Deep Linear Network Dynamics* |
| $N$ | number of training examples | *Generalization*, *Minibatch Gradient Noise* |
| | number of (non-embedding) parameters | *Loss Is Set by Scale* |
| | number of spins or neurons | *Ising Model & Ferromagnets*, *Hopfield Networks* |
| $S$ | entropy | physics pages |
| | number of optimizer steps | *Critical Batch Size* |
| | sharpness (in the self-stabilization equation) | *Hyperparameters Decide Which Minima Are Reachable* |
| $T$ | temperature | physics pages, *Langevin Dynamics* |
| | number of tasks | *Similar Representations Across Networks* |
| $\lambda$ | an eigenvalue / curvature | *Hessian & Curvature*, *ODEs & Dynamical Systems* |
| | weight-decay strength | *Regularization & Weight Decay*, *Networks Learn Coarse Concepts First* |
| $\Sigma$ | covariance matrix (of inputs or of per-example gradients) | *Probability Basics*, *Minibatch Gradient Noise* |
| | $\Sigma^{yx}$: input–output correlation matrix | *Deep Linear Network Dynamics* |
| $K$ | kernel / Gram matrix | *Kernel Methods*, *Tools for Representational Alignment* |
| | Lipschitz constant | *Multivariable Calculus* |
| $\Theta$ | neural tangent kernel | *Neural Tangent Kernel & Linearization* |
| $m$ | magnetization | *Ising Model & Ferromagnets*, *Mean-Field Theory* |
| | number of synonyms per symbol | *Hierarchical & Compositional Data Models* |

## Physics ↔ machine learning dictionary

| Physics | Machine learning |
|---|---|
| energy / Hamiltonian $H(s)$ | loss $L(w)$ |
| microstate $s$ | parameter vector $w$ |
| temperature $T$ | noise level (roughly $\eta/B$ for SGD) |
| Boltzmann distribution $e^{-H/k_BT}$ | posterior / stationary distribution $e^{-L/T}$ |
| free energy $F = E - TS$ | negative ELBO; loss traded off against basin width |
| order parameter | a quantity that switches on at a transition (e.g. a mode's strength) |
| coupling $J_{ij}$ | weight $W_{ij}$ |
