# Parameter Space, Function Space & the Loss Landscape

## Parameter space

A network with $n$ parameters is a single point $w \in \mathbb{R}^n$ in **parameter space** (also called weight space). Initialization picks a starting point, and training traces a path through the space.

## Function space

Each point $w$ gives a function $f_w$, the input–output map the network computes. **Function space** is the space of these functions. The map $w \mapsto f_w$ is many-to-one: permuting hidden units, or rescaling weights between layers in a linear or ReLU network, changes $w$ without changing $f_w$ (see parameter symmetries). Distances also differ between the two spaces: a small step in parameters can change the function a lot, and a large one can change it not at all.

## The loss landscape

The training loss $L(w)$, the average loss of $f_w$ on the training data, is a height over parameter space: the **loss landscape**. Its local shape is described by its slope (the gradient) and its curvature (the Hessian, whose largest eigenvalue is the sharpness). Its notable features are:

- **Minima**, which in overparameterized networks are rarely isolated points; they form connected valleys of equally good solutions.
- **Saddle points**, where the gradient is zero but the loss decreases in some directions, and the **plateaus** around them.
- **Flat directions**, along which the loss does not change at all, often created by parameter symmetries.

## Convex in function space, not in parameter space

With squared error, the loss is convex in the network's outputs. Composing it with $w \mapsto f_w$ breaks this. For a two-layer scalar linear network $f(x) = abx$ fitting a target of strength $s$, the loss $\tfrac12 (s - ab)^2$ is convex in the product $u = ab$. In $(a, b)$, however, the origin is a saddle (Hessian eigenvalues $\pm s$) and the minima form the hyperbola $ab = s$. Which minimum training reaches, how sharp it is, and which path it takes are therefore questions about the parameterization and the optimizer, not only about the task.

## Where it shows up

- *Solution Biases*: where the network starts in parameter space decides where it ends up.
- *Hyperparameters Decide Which Minima Are Reachable*: step size and batch size decide which minima of the landscape are reachable.
- *Networks Learn Coarse Concepts First*: symmetry breaking happens in parameter space, not in the learned function.
