# Critical Batch Size

Fix a target loss. Training to it takes some number of optimizer steps $S$ and some number of training samples $E = BS$. McCandlish et al. (2018) find that every batch size lands on the same hyperbola:

$$\left(\frac{S}{S_{\min}} - 1\right)\left(\frac{E}{E_{\min}} - 1\right) = 1.$$

$S_{\min}$ is reached with infinitely large batches (exact gradients) and $E_{\min}$ with very small ones.

## The knee of the curve

Solving for each cost as a function of $B$ gives

$$S(B) = S_{\min}\left(1 + \frac{B_{\text{crit}}}{B}\right), \qquad E(B) = E_{\min}\left(1 + \frac{B}{B_{\text{crit}}}\right), \qquad B_{\text{crit}} = \frac{E_{\min}}{S_{\min}}.$$

At $B = B_{\text{crit}}$ both costs are exactly twice their minimum.

- **$B \ll B_{\text{crit}}$, perfect scaling:** doubling the batch halves the steps at almost no extra data cost.
- **$B \gg B_{\text{crit}}$, diminishing returns:** the steps barely fall while the data bill grows linearly in $B$.

## Predicting it

$B_{\text{crit}}$ is well predicted by the gradient noise scale, $B_{\text{crit}} \approx B_{\text{noise}} = \operatorname{tr}(\Sigma)/\lVert G\rVert^2$, which can be measured at a single point in training. Because $B_{\text{noise}}$ grows as the loss falls, $B_{\text{crit}}$ grows too, which motivates batch-size ramps.

## Where it shows up

- *Hyperparameters Decide Which Minima Are Reachable*: the steps/samples tradeoff and its derivation.
- *Loss Is Set by Scale*: Kaplan et al. (2020) train near $B_{\text{crit}}$ and find it also follows a power law in the loss.
