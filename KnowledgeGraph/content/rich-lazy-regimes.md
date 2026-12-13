# Rich vs Lazy Training

The same architecture can train in two qualitatively different ways, depending on the scale of its initialization.

- **Lazy regime:** parameters barely move from $w_0$, so the network stays close to its linearization and behaves like a kernel method with the fixed neural tangent kernel. Features are not learned.
- **Rich regime:** parameters travel far relative to their initial size and the internal representation changes. The network learns features.

## What sets the regime

Chizat, Oyallon & Bach (2019) scale the model's output by $\alpha$. For large $\alpha$, the distance the parameters need to travel to fit the data scales as $1/\alpha$, so training is lazy. For positively homogeneous networks, a large $\alpha$ is the same as a large initialization norm. Woodworth et al. (2020) show for simple models that small initializations give rich training instead. Kunin et al. (2024) refine this: the conserved imbalance between layers, fixed at initialization, controls how fast the network becomes rich.

Laziness depends on the model's scale and Jacobian at $w_0$, not on how $w_0$ was produced. A pre-trained model is just another starting point.

## A tension

Small weights are the most flexible, but learning grows the weight norm, which carries the network toward the large-norm region where it moves least. This may be part of why warm starts generalize worse and continual learning loses plasticity.

## Where it shows up

- *Solution Biases*: the main treatment.
- *Networks Learn Coarse Concepts First*: small initialization places the network in the rich regime near the origin, and grokking has been described as a lazy-to-rich transition (Kumar et al. 2024).
- *Limits of Learning*, *Universal Phenomena*.
