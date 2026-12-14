# Minibatch Gradient Noise

Stochastic gradient descent estimates the gradient from a batch of $B$ examples instead of the whole dataset. Write the per-example gradients as $g_i$, with mean $G$ (the full-batch gradient) and covariance $\Sigma$. The batch gradient $g_B$ is unbiased, $\mathbb{E}[g_B] = G$, and its error shrinks like $1/B$:

$$\mathbb{E}\,\lVert g_B - G\rVert^2 = \frac{\operatorname{tr}(\Sigma)}{B}.$$

Sampling without replacement from $N$ examples multiplies this by $(N - B)/(N - 1)$.

## Gradient noise scale

The batch gradient is mostly signal when this error is small compared with $\lVert G\rVert^2$, and mostly noise when it is large. The two are equal at

$$B_{\text{noise}} = \frac{\operatorname{tr}(\Sigma)}{\lVert G\rVert^2}.$$

A curvature-weighted version, $\operatorname{tr}(H\Sigma)/G^\top H G$, comes out of a quadratic analysis and agrees with this when the Hessian is a multiple of the identity (McCandlish et al. 2018).

## It grows during training

As the loss falls, $\lVert G\rVert$ shrinks toward zero, but individual examples keep disagreeing, so $\operatorname{tr}(\Sigma)$ stays roughly put. The noise scale therefore rises over training, and larger batches only become worthwhile later.

## Why full-batch theory still applies

Large-batch steps average toward the expected gradient $G$. Results derived for full-batch gradient descent, such as the mode-by-mode learning of deep linear networks, describe what SGD does on average.

## Where it shows up

- *Hyperparameters Decide Which Minima Are Reachable*: the noise scale measured exactly on a teacher–student linear model.
- *Networks Learn Coarse Concepts First*: the expected gradient's pull on each mode is what orders learning.
